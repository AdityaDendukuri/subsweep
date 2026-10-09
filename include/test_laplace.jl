using LinearAlgebra
using Random
using Distributions

Random.seed!(1)

# A nonsymmetric M-matrix. Its row sums w are physical exit rates.
Random.seed!(1)
n = 5

# Random nonsymmetric M-matrix
A = rand(n, n)
A[diagind(A)] .= 0
w = rand(n) .+ 0.1
R = Diagonal(vec(sum(A, dims=2)) + w) - A

i = 3
j = 2
s = 0.4
N = 1_000000
n = size(R, 1)
w = R * ones(n)

# R = LU gives the proposal sweep.
factor = lu(R, NoPivot())
L, U = Matrix(factor.L), Matrix(factor.U)
z = U * ones(n)

# R + sI = L_s U_s gives the shifted event weights.
shifted_factor = lu(R + s * I, NoPivot())
L_s, U_s = Matrix(shifted_factor.L), Matrix(shifted_factor.U)
z_s = U_s * ones(n)


exit_state = zeros(Int, N)
weight = ones(N)

for label in 1:N
    # First stage
    k = i
    while true
        p = vcat(z[k] / U[k, k], -U[k, (k + 1):n] / U[k, k])
        p_s = vcat(z_s[k] / U_s[k, k], -U_s[k, (k + 1):n] / U_s[k, k])     

        event = rand(Categorical(p))
        weight[label] *= p_s[event] / p[event]

        if event == 1
            break
        end
        k += event - 1
    end

    # Second stage
    while true

        p_move = -L[k, 1:(k - 1)] .* z[1:(k - 1)] / (L[k, k] * z[k])
        p_exit = w[k] / (L[k, k] * z[k])
        p = vcat(p_move, p_exit)

        p_move_s = -L_s[k, 1:(k - 1)] .* z_s[1:(k - 1)] / (L_s[k, k] * z_s[k])
        p_exit_s = w[k] / (L_s[k, k] * z_s[k])
        p_kill_s = s / (L_s[k, k] * z_s[k])
        p_s = vcat(p_move_s, p_exit_s)

        @assert isapprox(sum(p), 1.0; atol=1e-12)
        @assert isapprox(sum(p_s) + p_kill_s, 1.0; atol=1e-12)

        event = rand(Categorical(p))
        weight[label] *= p_s[event] / p[event]

        if event == length(p)
            exit_state[label] = k
            break
        end
        k = event
    end
end

# Direct solves 
e_i = zeros(n)
e_i[i] = 1.0
Z_ij = (R' \ e_i)[j]
shifted_Z_ij = ((R + s * I)' \ e_i)[j]
exact = shifted_Z_ij / Z_ij

labels = findall(==(j), exit_state)
sampled = sum(weight[labels]) / length(labels)

println("conditional transform for i = $i, j = $j")
println("sampled = ", sampled)
println("exact   = ", exact)

@assert abs(sampled - exact) < 2e-3
