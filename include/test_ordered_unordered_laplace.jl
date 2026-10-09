using Distributions
using LinearAlgebra
using Random

Random.seed!(1)
n = 100

# Random nonsymmetric M-matrix
A = rand(n, n)
A[diagind(A)] .= 0
w = rand(n) .+ 0.1
R = Diagonal(vec(sum(A, dims=2)) + w) - A

i, j = 2, 10
s = 0.4
n_samples = 100_000
identity = Matrix{Float64}(I, n, n)

factor = lu(R, NoPivot())
L, U = Matrix(factor.L), Matrix(factor.U)
inverse_L = L \ identity
inverse_U = U \ identity

shifted_factor = lu(R + s * I, NoPivot())
shifted_L, shifted_U = Matrix(shifted_factor.L), Matrix(shifted_factor.U)
shifted_inverse_L = shifted_L \ identity
shifted_inverse_U = shifted_U \ identity

# only l >= max(i,j) contributes because the factors are triangular
l = max(i, j):n
Z = inverse_U * inverse_L

# distribution of l conditional on entrance i and last internal state j
probability = inverse_U[i, l] .* inverse_L[l, j] / Z[i, j]

# laplace-transform value carried by each possible l
value = (shifted_inverse_U[i, l] ./ inverse_U[i, l]) .*
        (shifted_inverse_L[l, j] ./ inverse_L[l, j])

# sum over every l
summed = sum(probability .* value)

# ordered (retain one sampled l for every labeled trajectory)
ordered_l = rand(Categorical(probability), n_samples)
ordered = sum(value[ordered_l]) / n_samples

# unordered (retain only the number of trajectories assigned to each l)
unordered_count = rand(Multinomial(n_samples, probability))
unordered = sum(unordered_count .* value) / n_samples

resolvent = inv(R + s * I)[i, j] / Z[i, j]

println("states = ", n)
println("possible l values = ", length(l))
println("sum over l = ", summed)
println("ordered n_samples = ", ordered)
println("unordered counts = ", unordered)
println("resolvent ratio = ", resolvent)

@assert isapprox(summed, resolvent)
@assert isapprox(ordered, resolvent; atol=5e-3)
@assert isapprox(unordered, resolvent; atol=5e-3)
