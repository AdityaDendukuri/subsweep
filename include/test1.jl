using LinearAlgebra
using Random
using Distributions

Random.seed!(1)
n = 100

# Random nonsymmetric M-matrix
A = rand(n, n)
A[diagind(A)] .= 0

w = rand(n) .+ 0.1
R = Diagonal(vec(sum(A, dims=2)) + w) - A

# R = L*U
F = lu(R, NoPivot())
L = Matrix(F.L)
U = Matrix(F.U)

# z = L^-1*w = U*1
z = U * ones(n)


function sample_exits(L, U, w, z, i, N)
    n = size(U, 1)

    #  i -> intermediate indices l
    walkers = zeros(Int, n)
    walkers[i] = N

    intermediate = zeros(Int, n)

    for l in i:n
        m = walkers[l]

        if m == 0
            continue
        end

        # Stop at l or move to a larger index
        p_stop = z[l] / U[l, l]
        p_move = -U[l, (l+1):n] / U[l, l]

        p = vcat(p_stop, p_move)

        @assert all(p .>= -1e-12)
        @assert isapprox(sum(p), 1.0; rtol=1e-6)

        # Remove tiny roundoff errors before Multinomial
        p = max.(p, 0.0)
        p ./= sum(p)

        draw = rand(Multinomial(m, p))

        # Walkers stopping at l
        intermediate[l] += draw[1]

        # Remaining walkers move upward
        walkers[(l+1):n] .+= draw[2:end]

        walkers[l] = 0
    end


    #  intermediate indices -> exits k
    walkers = copy(intermediate)
    exits = zeros(Int, n)

    for k in n:-1:1
        m = walkers[k]
        if m == 0
            continue
        end
        denom = L[k, k] * z[k]

        # Move to a smaller index or exit from k
        p_move = -L[k, 1:(k-1)] .* z[1:(k-1)] / denom
        p_exit = w[k] / denom

        p = vcat(p_move, p_exit)

        @assert all(p .>= -1e-12)
        @assert isapprox(sum(p), 1.0; rtol=1e-6)

        p = max.(p, 0.0)
        p ./= sum(p)

        draw = rand(Multinomial(m, p))

        # Walkers moving downward
        walkers[1:(k-1)] .+= draw[1:end-1]

        # Walkers exiting from k
        exits[k] += draw[end]

        walkers[k] = 0
    end

    return exits
end


# Starting state i
i = 5

# Exact exit distribution over k
# Need R' because we want row i of R^-1
e = zeros(n)
e[i] = 1.0
p_exact = (R' \ e) .* w


for N in [1_000, 10_000, 100_000, 1_000_000]

    counts = sample_exits(L, U, w, z, i, N)

    @assert sum(counts) == N

    p_sample = counts / N
    error = norm(p_sample - p_exact)

    println(
        "N = ", N,
        ", error = ", error,
        ", sqrt(N)*error = ", sqrt(N) * error
    )
end
