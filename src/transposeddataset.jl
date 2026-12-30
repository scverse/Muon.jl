# Julia stores arrays in column-major order, whereas NumPy stores arrays in row-major order.
# Both languages save arrays to HDF5 following their memory layout, so arrays that were saved
# using h5py are transposed in Julia and vice versa. To guarantee compatibility for backed files,
# we need an additional translation layer that transposes array accesses

struct TransposedDataset{G <: Union{HDF5DiskArrays.Dataset, ZArray}, T, N} <: AbstractArray{T, N}
    dset::G

    function TransposedDataset(dset::Union{HDF5DiskArrays.Dataset, ZArray})
        return new{typeof(dset), eltype(dset), ndims(dset)}(dset)
    end
end

TransposedDataset(dset::HDF5.Dataset) = TransposedDataset(HDF5DiskArrays.Dataset(dset))

function Base.getproperty(dset::TransposedDataset{HDF5DiskArrays.Dataset}, s::Symbol)
    if s === :id
        return parent(getfield(dset, :dset)).id
    elseif s === :file
        return parent(getfield(dset, :dset)).file
    elseif s === :xfer
        return parent(getfield(dset, :dset)).xfer
    else
        return getfield(dset, s)
    end
end

function Base.getproperty(dset::TransposedDataset{<:ZArray}, s::Symbol)
    if s === :storage
        return getfield(dset, :dset).storage
    elseif s === :path
        return getfield(dset, :dset).path
    else
        return getfield(dset, s)
    end
end

HDF5.filename(dset::TransposedDataset{HDF5DiskArrays.Dataset}) = HDF5.filename(parent(dset.dset))
HDF5.copy_object(src_obj::TransposedDataset, dst_parent::Union{HDF5.File, HDF5.Group}, dst_path::AbstractString) =
    copy_object(src_obj.dset, dst_parent, dst_path)
Base.isvalid(dset::TransposedDataset{HDF5DiskArrays.Dataset}) = isvalid(dset.dset)
Base.isvalid(dset::TransposedDataset{<:ZArray}) = true
function HDF5.readmmap(dset::TransposedDataset{HDF5DiskArrays.Dataset}, ::Type{T}) where {T}
    return HDF5.readmmap(parent(dset.dset), T)'
end
HDF5.ismmappable(dset::TransposedDataset{HDF5DiskArrays.Dataset}) = HDF5.ismmappable(parent(dset.dset))
HDF5.iscontiguous(dset::TransposedDataset{HDF5DiskArrays.Dataset}) = HDF5.iscontiguous(parent(dset.dset))

Base.to_index(A::HDF5DiskArrays.Dataset, I::AbstractUnitRange{<:Unsigned}) = Base.to_index(A, UnitRange{Int}(I)) # hyperslab only supports Int indexes
Base.ndims(dset::TransposedDataset) = ndims(dset.dset)
Base.size(dset::TransposedDataset) = reverse(size(dset.dset))
Base.size(dset::TransposedDataset, d::Integer) = size(dset.dset, ndims(dset.dset) - d + 1)

Base.lastindex(dset::TransposedDataset) = length(dset)
Base.lastindex(dset::TransposedDataset, d::Int) = size(dset, d)
HDF5.datatype(dset::TransposedDataset) = datatype(dset.dset)
Base.read(dset::TransposedDataset{<:ZArray}) = read_matrix(dset.dset)
Base.read(dset::TransposedDataset{<:HDF5DiskArrays.Dataset}) = read_matrix(parent(dset.dset))

Base.getindex(dset::TransposedDataset, i::Integer) = getindex(dset.dset, to_indices(dset, (CartesianIndices(dset)[i],)))

function Base.getindex(dset::TransposedDataset, I::Integer...)
    mat = getindex(dset.dset, reverse(I)...)
    return ndims(mat) == 1 ? mat : mat'
end

function Base.getindex(dset::TransposedDataset, I...)
    @boundscheck checkbounds(dset, I...)
    I = to_indices(dset, I)
    emptydims = Vector{UInt8}()
    for (j, i) ∈ enumerate(I)
        if !(i isa Colon) && isempty(i) # Colon doesn't support isempty
            push!(emptydims, j)
        end
    end
    if !isempty(emptydims)
        dims = collect(size(dset))
        dims[emptydims] .= UInt8(0)
        @inbounds return Array{T, N}(undef, dims...)[I...]
    end
    mat = getindex(dset.dset, reverse(I)...)
    return ndims(mat) == 1 ? mat : mat'
end

Base.setindex!(dset::TransposedDataset, v, i::Int) = setindex!(dset.dset, v, ndims(dset.dset) - d + 1)
function Base.setindex!(dset::TransposedDataset, v, I::Integer...)
    if ndims(v) > 1
        v = copy(v')
    end
    setindex!(dset.dset, v, reverse(I)...)
end
function Base.setindex!(dset::TransposedDataset, v, I...)
    if ndims(v) > 1
        v = copy(v')
    end
    setindex!(dset.dset, v, reverse(I)...)
end

Base.eachindex(dset::TransposedDataset) = CartesianIndices(size(dset))

function Base.show(io::IO, dset::TransposedDataset{HDF5DiskArrays.Dataset})
    if isvalid(dset)
        print(
            io,
            "Transposed ",
            join(size(dset), "×"),
            " HDF5 dataset: ",
            HDF5.name(dset.dset),
            " (file: ",
            dset.file.filename,
            " xfer_mode: ",
            dset.xfer.id,
            ")",
        )
    else
        print(io, "Transposed HDF5 dataset: (invalid)")
    end
end

function Base.show(io::IO, dset::TransposedDataset{<:ZArray})
    if isvalid(dset)
        print(io, "Transposed ", join(size(dset), "×"), " Zarr dataset: ", dset.path, " (storage: ", dset.storage, ")")
    else
        print(io, "Transposed Zarr datset: (invalid)")
    end
end

function Base.show(io::IO, ::MIME"text/plain", dset::TransposedDataset)
    if get(io, :compact, false)::Bool
        show(io, dset)
    else
        print(io, HDF5._tree_icon(HDF5.Dataset), " ", dset)
    end
end
