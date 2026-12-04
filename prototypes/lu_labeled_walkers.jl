using LinearAlgebra
using Random
using Distributions

Random.seed!(1)
n = 10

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


# Split ordered walkers according to probabilities p
function split_labels(labels, p)
    m = length(labels)

    counts = rand(Multinomial(m, p))

    # Randomly assign the labels to the sampled groups
    shuffled = shuffle(labels)

    groups = Vector{Vector{Int}}()
    first = 1

    for count in counts
        if count == 0
            push!(groups, Int[])
        else
            push!(groups, shuffled[first:first+count-1])
            first += count
        end
    end

    return groups
end


function sample_exits_ordered(L, U, w, z, i, N)
    n = size(U, 1)

    # Each trajectory has a permanent label 1,...,N
    walkers = [Int[] for _ in 1:n]
    walkers[i] = collect(1:N)

    intermediate = [Int[] for _ in 1:n]


    # i -> intermediate l

    for l in i:n
        labels = walkers[l]

        isempty(labels) && continue

        p_stop = z[l] / U[l, l]
        p_move = -U[l, (l+1):n] / U[l, l]

        p = vcat(p_stop, p_move)

        @assert all(p .>= -1e-12)
        @assert isapprox(sum(p), 1.0; rtol=1e-6)

        p = max.(p, 0.0)
        p ./= sum(p)

        groups = split_labels(labels, p)

        # Labels that stop at l
        append!(intermediate[l], groups[1])

        # Labels that move to larger indices
        for r in (l+1):n
            append!(walkers[r], groups[r - l + 1])
        end

        empty!(walkers[l])
    end


    #  intermediate l -> exit k
    walkers = deepcopy(intermediate)

    # exit_state[q] = exit state of trajectory q
    exit_state = zeros(Int, N)

    for k in n:-1:1
        labels = walkers[k]

        isempty(labels) && continue

        denom = L[k, k] * z[k]

        p_move = -L[k, 1:(k-1)] .* z[1:(k-1)] / denom
        p_exit = w[k] / denom

        p = vcat(p_move, p_exit)

        @assert all(p .>= -1e-12)
        @assert isapprox(sum(p), 1.0; rtol=1e-6)

        p = max.(p, 0.0)
        p ./= sum(p)

        groups = split_labels(labels, p)

        # Labels moving to smaller indices
        for r in 1:(k-1)
            append!(walkers[r], groups[r])
        end

        # Labels exiting from k
        for label in groups[end]
            exit_state[label] = k
        end

        empty!(walkers[k])
    end

    return exit_state
end


# Starting state
i = 5

# Exact exit distribution
e = zeros(n)
e[i] = 1.0
p_exact = (R' \ e) .* w


for N in [10, 100, 1_000, 10_000, 100_000]

    exits = sample_exits_ordered(L, U, w, z, i, N)

    # Check every trajectory received an exit state
    @assert all(exits .> 0)

    # Convert ordered exits to empirical distribution
    counts = [count(==(k), exits) for k in 1:n]
    p_sample = counts / N

    error = norm(p_sample - p_exact)

    println(
        "N = ", N,
        ", error = ", error,
    )
end
