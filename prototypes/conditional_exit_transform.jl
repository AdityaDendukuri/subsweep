using LinearAlgebra
using Random

Random.seed!(1)
n = 10

# Random nonsymmetric M-matrix R with physical exit rates w = R*1.
A = rand(n, n)
A[diagind(A)] .= 0
w = rand(n) .+ 0.1
R = Diagonal(vec(sum(A, dims=2)) + w) - A

# Entrance state i and last internal state j.
i, j = 3, 2
e_i = zeros(n)
e_i[i] = 1

function inverse_factors(R)
    F = lu(R, NoPivot())
    L, U = Matrix(F.L), Matrix(F.U)
    identity = Matrix{Float64}(I, size(R)...)
    return U \ identity, L \ identity
end

Uinv, Linv = inverse_factors(R)
Z_ij = (R' \ e_i)[j]

# Probability of the intermediate factor index Lambda, conditional on i and j.
weight = Uinv[i, :] .* Linv[:, j]
active = findall(>(1e-14), weight)
probability = weight[active] / Z_ij

function factor_channel_ratios(s)
    Uinv_s, Linv_s = inverse_factors(R + s * I)
    [Uinv_s[i, l] / Uinv[i, l] * Linv_s[l, j] / Linv[l, j] for l in active]
end

function factor_transform(s)
    dot(probability, factor_channel_ratios(s))
end

function exact_transform(s)
    ((R + s * I)' \ e_i)[j] / Z_ij
end

function sample_categorical(p)
    u, total = rand(), 0.0
    for q in eachindex(p)
        total += p[q]
        u <= total && return q
    end
    return lastindex(p)
end

function sampled_transform(s, samples)
    channel = factor_channel_ratios(s)
    sum(channel[sample_categorical(probability)] for _ in 1:samples) / samples
end

println("conditional Laplace transform for i=$i, j=$j")
println("s       resolvent       factor sum      sampled Lambda")
for s in (0.0, 0.01, 0.1, 1.0)
    exact = exact_transform(s)
    factored = factor_transform(s)
    sampled = sampled_transform(s, 100_000)
    println(rpad(s, 7), rpad(round(exact, digits=8), 16),
            rpad(round(factored, digits=8), 16), round(sampled, digits=8))
    @assert isapprox(factored, exact; atol=1e-12)
end

# The derivative at s=0 gives the conditional expected exit time.
h = 1e-6
Z_i = R' \ e_i
Z2_i = R' \ Z_i
two_solve_mean = Z2_i[j] / Z_i[j]
factor_mean = (1 - factor_transform(h)) / h

println("\nconditional expected exit time")
println("two solves:        ", two_solve_mean)
println("factor derivative: ", factor_mean)

