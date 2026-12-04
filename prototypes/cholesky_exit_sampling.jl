using LinearAlgebra
using Random

Random.seed!(1)
n = 10

# Random symmetric M-matrix
A = rand(n, n)
A = (A + A') / 2
A[diagind(A)] .= 0

w = rand(n) .+ 0.1
R = Diagonal(vec(sum(A, dims=2)) + w) - A

# R = C*C'
C = Matrix(cholesky(Symmetric(R)).L)

# z = C^-1*w = C'*1
z = C' * ones(n)


function sample_prob(p)
    u = rand()
    s = 0.0

    for j in eachindex(p)
        s += p[j]
        if u <= s
            return j
        end
    end

    return lastindex(p)
end


function sample_exit(C, w, z, i)
    n = size(C, 1)

    # sample intermediate l
    l = i

    while true
        destinations = l:n

        p_stop = z[l] / C[l, l]
        p_move = -C[l+1:n, l] / C[l, l]

        p = vcat(p_stop, p_move)
        @assert isapprox(sum(p), 1.0; rtol=1e-6) 

        j = sample_prob(p)
        l_new = destinations[j]

        if l_new == l
            break
        end

        l = l_new
    end

    # sample exit k
    k = l

    while true
        denom = C[k, k] * z[k]

        p_move = -C[k, 1:k-1] .* z[1:k-1] / denom
        p_exit = w[k] / denom

        p = vcat(p_move, p_exit)

        @assert isapprox(sum(p), 1.0;rtol= 1e-6) 
        j = sample_prob(p)

        # exit from k
        if j == k
            return k
        end

        k = j
    end
end


# Starting state i
i = 5

# Exact exit distribution over k
e = zeros(n)
e[i] = 1.0
p_exact = (R \ e) .* w


for N in [1_000, 10_000, 100_000, 1_000_000]

    counts = zeros(Int, n)

    for _ in 1:N
        k = sample_exit(C, w, z, i)
        counts[k] += 1
    end

    p_sample = counts / N
    error = norm(p_sample - p_exact)

    println(
        "N = ", N,
        ", error = ", error,
        ", sqrt(N)*error = ", sqrt(N) * error
    )
end
