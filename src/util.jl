function Base.sort!(idx::AbstractArray, vals::AbstractArray...)
    if !issorted(idx)
        ordering = sortperm(idx)
        permute!(idx, ordering)
        for v ∈ vals
            permute!(v, ordering)
        end
    end
end

backed_matrix(obj::Group) = SparseDataset(obj)
# Julia stores arrays in column-major order, whereas NumPy stores arrays in row-major order.
# Both languages save arrays to HDF5 following their memory layout, so arrays that were saved
# using h5py are transposed in Julia and vice versa. To guarantee compatibility for backed files,
# we need a PermutedDimsArray
backed_matrix(obj::AbstractDiskArray) = PermutedDimsArray(obj, ndims(obj):-1:1)

function hdf5_object_name(obj::Union{HDF5.File, HDF5.Group, HDF5.Dataset})
    name = HDF5.name(obj)
    return name[(last(findlast("/", name)) + 1):end]
end

function find_unique_colnames(colnames::AbstractSet{<:AbstractString}, ncols::Unsigned)
    nchars = 16
    allunique = false
    local unique_colnames::Set{String}
    while !allunique
        unique_colnames = Set(randstring(nchars) for _ ∈ 1:ncols)
        allunique = length(unique_colnames) == ncols && isempty(unique_colnames ∩ colnames)
        nchars *= 2
    end
    return unique_colnames
end

function find_unique_colnames(mdata::AbstractMuData, property::Symbol, ncols::Unsigned)
    return find_unique_colnames(
        Set(
            Iterators.flatten(
                Iterators.map(x -> names(getproperty(x, property)), Iterators.flatten(((mdata,), values(mdata.mod)))),
            ),
        ),
        ncols,
    )
end

function index_duplicates(idx::AbstractArray{T}) where {T}
    counter = Dict{T, UInt8}()
    dup_idx = Vector{UInt8}(undef, length(idx))
    for (i, val) ∈ enumerate(idx)
        if val in keys(counter)
            count = counter[val] + 1
        else
            count = 0
        end
        dup_idx[i] = counter[val] = count
    end
    return dup_idx
end

function minimum_unsigned_type_for_n(n::Number)
    local mintype::Type
    for type ∈ [UInt8, UInt16, UInt32, UInt64, UInt128]
        mval = typemax(type)
        if mval >= n
            mintype = type
            break
        end
    end
    return mintype
end

@inline function convertidx(idx::Union{OrdinalRange, Colon, AbstractVector{<:Integer}}, ref::AbstractIndex)
    return idx
end
@inline function convertidx(idx::Integer, ref::AbstractIndex)
    return idx:idx
end
@inline convertidx(idx::Union{AbstractString, AbstractVector{<:AbstractString}}, ref::AbstractIndex) = ref[idx, true]
@inline convertidx(idx::AbstractVector{Bool}, ref::AbstractIndex) = findall(idx)

Base.axes(A::Union{AbstractMuData, AbstractAnnData}) = map(n -> Base.OneTo(n), size(A))

"""
    isbacked(ad::Union{AbstractMuData, AbstractAnnData})::Bool

Return `true` if `ad` is backed on disk, and `false` otherwise.

See also [`readh5ad`](@ref), [`readzarrad`](@ref), [`readh5mu`](@ref), [`readzarrmu`](@ref).
"""
isbacked(ad::Union{AbstractMuData, AbstractAnnData}) = !isnothing(file(ad))

@inline function Base.checkbounds(::Type{Bool}, A::Union{AbstractMuData, AbstractAnnData}, I...)
    Base.checkbounds_indices(
        Bool,
        axes(A),
        Tuple(i isa AbstractString || i isa AbstractVector{<:AbstractString} ? (:) : i for i ∈ I),
    )
end

@inline function Base.checkbounds(A::Union{AbstractMuData, AbstractAnnData}, I...)
    checkbounds(Bool, A, I...) || throw(BoundsError(A, I))
    nothing
end

function Base.summary(A::Union{AbstractMuData, AbstractAnnData})
    s = size(A)
    return "$(typeof(A)) with $(s[1]) observations and $(s[2]) variables"
end

Base.summary(io::IO, A::Union{AbstractMuData, AbstractAnnData}) = print(io, summary(A))

Base.firstindex(A::Union{AbstractMuData, AbstractAnnData}, d::Integer) = 1
Base.lastindex(A::Union{AbstractMuData, AbstractAnnData}, d::Integer) = size(A, d)

Base.copy(d::Union{MuDataView, AnnDataView}) = parent(d)[parentindices(d)...]

function duplicateindices(v::Muon.Index{T, I}) where {T <: AbstractString, I <: Integer}
    varnames = Dict{T, Vector{Int64}}()

    for i ∈ eachindex(v)
        if haskey(varnames, v[i])
            push!(varnames[v[i]], i)
        else
            varnames[v[i]] = [i]
        end
    end

    filter!(x -> length(last(x)) > 1, varnames)
    varnames
end

function write_metadata(parent::Group, adata::Union{<:AbstractAnnData, <:AbstractMuData}; compress::UInt8=0x9)
    for attrname ∈ (:obs, :var)
        df = disallowmissing(getproperty(adata, attrname), error=false)
        index = getproperty(adata, Symbol(string(attrname) * "_names"))
        if "index" ∈ metadatakeys(df)
            deletemetadata!(df, "index")
        end
        write_attr(parent, string(attrname), df, fallbackindex=index, compress=compress)
    end
    write_attr(parent, "obsm", adata.obsm, compress=compress)
    write_attr(parent, "obsp", adata.obsp, compress=compress)
    write_attr(parent, "varm", adata.varm, compress=compress)
    write_attr(parent, "varp", adata.varp, compress=compress)
    write_attr(parent, "uns", adata.uns, compress=compress)
end
