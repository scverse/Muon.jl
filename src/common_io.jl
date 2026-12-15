struct Accessor # this is only for allowing lossless roundtrips
    project::String
    json::String
end

function read_dataframe(g::Group)
    columns = read_attribute(g, "column-order")
    df = DataFrame()

    for col ∈ columns
        column = read_auto(g[col])
        if sum(size(column) .> 0x1) > 0x1
            @warn "column $col has more than 1 dimension for data frame $(object_name(g)), skipping"
        end
        df[!, col] = column
    end

    if has_attribute(g, "_index")
        indexname = read_attribute(g, "_index")
        index = read_auto(g[indexname])
        df[!, indexname] = index

        if Missing <: eltype(index)
            @warn "Dataframe index for data frame $(object_name(g)) contains missing values. This is untested and may lead to surprising behavior."
        end
        metadata!(df, "index", indexname, style=:note)
    end

    return df
end

function read_dataframe_0_3_0(g::Group)
    if has_attribute(g, "df:columns")
        columns = read_attribute(g, "df:columns")
    else
        columns = read_auto(g["columns"])
    end
    df = DataFrame()
    for (colidx, colname) ∈ enumerate(columns)
        df[!, colname] = read_auto(g["column_$(colidx - 0x1)"])
    end
    if has_attribute(g, "df:index")
        idxname = columns[read_attribute(g, "df:index") + 0x1]
        if Missing <: eltype(df[!, idxname])
            @warn "Dataframe index for data frame $(object_name(g)) contains missing values. This is untested and may lead to surprising behavior."
        end
        metadata!(df, "index", idxname, style=:note)
    end

    return df
end

function read_matrix(f::Dataset)
    mat = read(f)

    if is_compound(f)
        return StructArray(mat)
    end

    if is_bool(f)
        mat = BitArray(mat)
    end

    if ndims(f) == 0
        return mat
    end
    if ndims(f) > 1
        mat = PermutedDimsArray(mat, ndims(mat):-1:1) # transpose for h5py compatibility
    end
    if has_attribute(f, "categories") # legacy
        categories = f[read_attribute(f, "categories")]
        ordered = has_attribute(categories, "ordered") && read_attribute(categories, "ordered") == true
        cats = read(categories)
        mat .+= 1
        mat = if ordered
            compress(
                CategoricalArray{eltype(cats), ndims(mat)}(
                    mat,
                    CategoricalPool{eltype(cats), eltype(mat)}(cats, ordered),
                ),
            )
        else
            PooledArray(PooledArrays.RefArray(mat), Dict{eltype(cats), eltype(mat)}(v => i for (i, v) ∈ enumerate(cats)))
        end
    end
    return mat
end

function read_matrix(f::Group)
    enctype = read_attribute(f, "encoding-type")

    if enctype == "csc_matrix" || enctype == "csr_matrix"
        shape = read_attribute(f, "shape")
        iscsr = enctype[1:3] == "csr"

        indptr = read(f, "indptr")
        indices = read(f, "indices")
        data = read(f, "data")

        indptr .+= 1
        indices .+= 1

        # the row indices in every column need to be sorted
        @views for (colstart, colend) ∈ zip(indptr[1:(end - 1)], indptr[2:end])
            sort!(indices[colstart:(colend - 1)], data[colstart:(colend - 1)])
        end

        if iscsr
            reverse!(shape)
        end
        mat = SparseMatrixCSC(shape..., indptr, indices, data)
        return iscsr ? mat' : mat
    elseif enctype == "categorical"
        ordered = read_attribute(f, "ordered") > 0
        categories = read(f, "categories")
        codes = read(f, "codes") .+ true

        T = any(iszero, codes) ? Union{Missing, eltype(categories)} : eltype(categories)
        if ordered
            mat = CategoricalArray{T}(undef, size(codes)...; levels=categories, ordered=ordered)
            copy!(mat.refs, codes)
        else
            mat = PooledArray(
                PooledArrays.RefArray(codes),
                Dict{T, eltype(codes)}(v => i for (i, v) ∈ enumerate(categories)),
            )
        end
        if ndims(mat) > 1
            mat = PermutedDimsArray(mat, ndims(mat):-1:1) # transpose for h5py compatibility
        end
        return mat
    else
        error("unknown encoding $enctype")
    end
end

function read_nullable_array(f::Group)
    mask = read_matrix(f["mask"])
    values = read(f["values"])
    return [m ? missing : v for (m, v) ∈ zip(mask, values)]
end

function read_nullable_boolean_array(f::Group)
    mask = read_matrix(f["mask"])
    values = read(f["values"])
    return [m ? missing : v!=0 for (m, v) ∈ zip(mask, values)]
end

function read_auto(f::Dataset)
    if has_attribute(f, "encoding-type")
        enctype = read_attribute(f, "encoding-type")
        if endswith(enctype, "scalar") || enctype == "string"
            return read_scalar(f)
        elseif enctype == "null"
            return nothing
        elseif enctype == "accessor" && read_attribute(f, "encoding-version") == "0.1.0"
            return Accessor(read_attribute(f, "accessor-project"), read_scalar(f))
        end
    end
    return read_matrix(f)
end
function read_auto(f::Group)
    if has_attribute(f, "encoding-type")
        enctype = read_attribute(f, "encoding-type")
        if enctype == "dataframe"
            if has_attribute(f, "encoding-version") && read_attribute(f, "encoding-version") == "0.3.0"
                return read_dataframe_0_3_0(f)
            else
                return read_dataframe(f)
            end
        elseif endswith(enctype, "matrix") || enctype == "categorical"
            return read_matrix(f)
        elseif enctype == "dict"
            return read_dict_of_mixed(f)
        elseif enctype ∈ ("nullable-integer", "nullable-string-array")
            return read_nullable_array(f)
        elseif enctype == "nullable-boolean"
            return read_nullable_boolean_array(f)
        else
            error("unknown encoding $enctype")
        end
    else
        return read_dict_of_mixed_0_1_0(f)
    end
end

function read_dict_of_mixed(f::Group)
    ret = Dict{
        String,
        Union{
            DataFrame,
            StructArray,
            <:AbstractArray{<:Number},
            <:CategoricalArray{<:Number},
            <:CategoricalArray{<:AbstractString},
            <:AbstractArray{<:Union{Integer, Missing}},
            <:AbstractArray{<:Union{<:AbstractString, Missing}},
            <:AbstractArray{Union{Bool, Missing}},
            <:AbstractString,
            <:Number,
            Nothing,
            Dict,
            Accessor,
        },
    }()
    encversion = has_attribute(f, "encoding-version") ? read_attribute(f, "encoding-version") : nothing
    if isnothing(encversion) || encversion == "0.1.0"
        for k ∈ keys(f)
            ret[k] = read_auto(f[k])
        end
    elseif encversion == "0.2.0"
        if has_attribute(f, "dict:keys")
            keys_ = read_attribute(f, "dict:keys")
        else
            keys_ = read_auto(f["keys"])
        end
        for (i, k) ∈ enumerate(keys_)
            ret[k] = read_auto(f["item_$(i - 1)"])
        end
    else
        error("unknown encoding version $encversion for dict encoding")
    end
    return ret
end

function write_attr(parent::Group, name::AbstractString, data; kwargs...)
    if haskey(parent, name)
        delete_object(parent, name)
    end
    write_impl(parent, name, data; kwargs...)
end

function write_impl(parent::Group, name::AbstractString, data::Number; kwargs...)
    dset = write_scalar(parent, name, data)
    write_attribute(dset, "encoding-type", "numeric-scalar")
    write_attribute(dset, "encoding-version", "0.2.0")
end

function write_impl(parent::Group, name::AbstractString, data::AbstractString; kwargs...)
    dset = write_scalar(parent, name, data)
    write_attribute(dset, "encoding-type", "string")
    write_attribute(dset, "encoding-version", "0.2.0")
end

function write_impl(parent::Group, name::AbstractString, data::Accessor; kwargs...)
    if get_option("write_compat") === WriteCompat_0_13
        @warn "Accessor found in data, but writing in compatibility profile $WriteCompat_0_13, which does not support accessors. Skipping accessor."
    else
        dset = write_scalar(parent, name, data.json)
        write_attribute(dset, "encoding-type", "accessor")
        write_attribute(dset, "encoding-version", "0.1.0")
        write_attribute(dset, "accessor-project", data.project)
    end
end

function write_impl(parent::Group, name::AbstractString, data::AbstractDict{<:AbstractString, <:Any}; kwargs...)
    if length(data) > 0
        g = create_group(parent, name)
        write_attribute(g, "encoding-type", "dict")
        if get_option("write_compat") === WriteCompat_0_13
            write_attribute(g, "encoding-version", "0.1.0")
            for (key, val) ∈ data
                write_impl(g, key, val; kwargs...)
            end
        else
            write_attribute(g, "encoding-version", "0.2.0")
            keys = Vector{keytype(data)}(undef, length(data))
            for (i, (key, val)) ∈ enumerate(data)
                write_impl(g, "item_$(i - 1)", val; kwargs...)
                keys[i] = key
            end
            write_attribute(g, "dict:keys", keys)
        end
    end
end

function write_impl(parent::Group, name::AbstractString, data::Union{CategoricalArray, PooledArray}; kwargs...)
    g = create_group(parent, name)
    write_attribute(g, "encoding-type", "categorical")
    write_attribute(g, "encoding-version", "0.2.0")
    write_attribute(g, "ordered", isa(data, CategoricalArray) && isordered(data))
    write_impl(g, "categories", unwrap.(levels(data)); kwargs...)
    write_impl(g, "codes", data.refs .- true; kwargs...)
end

function write_impl(
    parent::Group,
    name::AbstractString,
    data::AbstractDataFrame;
    fallbackindex::Union{AbstractVector{<:AbstractString}, Nothing}=nothing,
    kwargs...,
)
    g = create_group(parent, name)
    write_attribute(g, "encoding-type", "dataframe")

    if get_option("write_compat") === WriteCompat_0_13
        write_attribute(g, "encoding-version", "0.2.0")
        write_attribute(g, "column-order", names(data))

        if "index" ∈ metadatakeys(data)
            idxcolname = metadata(data, "index")
        elseif !isnothing(fallbackindex)
            idxcolname = "_index"
            if columnindex(data, idxcolname) > 0
                (idxcolname,) = find_unique_colnames(Set(names(data)), 0x1)
            end
            write_impl(g, idxcolname, fallbackindex; kwargs...)
        else
            throw(ArgumentError("No index found in dataframe and fallbackindex is nothing."))
        end

        for (name, column) ∈ pairs(eachcol(data))
            write_impl(g, string(name), column; kwargs...)
        end
        write_attribute(g, "_index", idxcolname)
    else
        write_attribute(g, "encoding-version", "0.3.0")
        write_attribute(g, "df:shape", collect(size(data)))

        for (i, (name, column)) ∈ enumerate(pairs(eachcol(data)))
            write_impl(g, "column_$(i - 1)", column; kwargs...)
        end

        columns = names(data)

        have_idx = false
        if "index" ∈ metadatakeys(data)
            idx_idx = findfirst(columns .== metadata(data, "index")) - 0x1
            have_idx = true
        elseif !isnothing(fallbackindex)
            idxcolname = "_index"
            if columnindex(data, idxcolname) > 0
                (idxcolname,) = find_unique_colnames(Set(names(data)), 0x1)
            end
            write_impl(g, "column_$(ncol(data))", fallbackindex; kwargs...)
            idx_idx = length(columns)
            push!(columns, idxcolname)
            have_idx = true
        end

        write_attribute(g, "df:columns", columns)
        if have_idx
            write_attribute(g, "df:index", idx_idx)
        end
    end
end

write_impl(parent::Group, name::AbstractString, data::SubArray; kwargs...) =
    write_impl(parent, name, copy(data); kwargs...)

function write_impl(parent::Group, name::AbstractString, data::AbstractArray{Union{Bool, Missing}}; kwargs...)
    g = create_group(parent, name)

    write_attribute(g, "encoding-type", "nullable-boolean")
    write_attribute(g, "encoding-version", "0.1.0")

    write_impl(g, "mask", ismissing.(data))
    write_impl(g, "values", Bool[ismissing(v) ? zero(Bool) : v for v ∈ data])
end

function write_impl(
    parent::Group,
    name::AbstractString,
    data::AbstractArray{Union{T, Missing}};
    kwargs...,
) where {T <: Integer}
    g = create_group(parent, name)
    write_attribute(g, "encoding-type", "nullable-integer")
    write_attribute(g, "encoding-version", "0.1.0")

    write_impl(g, "mask", ismissing.(data))
    write_impl(g, "values", T[ismissing(v) ? zero(T) : v for v ∈ data])
end

function write_impl(
    parent::Group,
    name::AbstractString,
    data::AbstractArray{Union{T, Missing}};
    kwargs...,
) where {T <: AbstractString}
    g = create_group(parent, name)
    write_attribute(g, "encoding-type", "nullable-string-array")
    write_attribute(g, "encoding-version", "0.1.0")

    write_impl(g, "mask", ismissing.(data))
    write_impl(g, "values", T[ismissing(v) ? one(T) : v for v ∈ data])
end

function write_impl(
    parentgrp::Group,
    name::AbstractString,
    data::AbstractArray,
    ;
    extensible::Bool=false,
    compress::UInt8=0x9,
    kwargs...,
)
    if ndims(data) > 1
        data =
            data isa PermutedDimsArray && typeof(data).parameters[3] == Tuple(ndims(data):-1:1) ? parent(data) :
            permutedims(data, ndims(data):-1:1) # transpose for h5py compatibility
    end                                             # copy because HDF5 apparently can't handle lazy Adjoints

    write_impl_array(parentgrp, name, data, compress, extensible)
end

function write_impl(
    parent::Group,
    name::AbstractString,
    data::SparseMatrixCSC{<:Number, <:Integer};
    transposed=false,
    kwargs...,
)
    g = create_group(parent, name)
    write_attribute(g, "encoding-type", transposed ? "csr_matrix" : "csc_matrix")
    write_attribute(g, "encoding-version", "0.1.0")

    shape = collect(size(data))
    transposed && reverse!(shape)
    write_attribute(g, "shape", shape)
    write_impl(g, "indptr", data.colptr .- true, extensible=true)
    write_impl(g, "indices", data.rowval .- true, extensible=true)
    write_impl(g, "data", data.nzval, extensible=true)
end

write_impl(
    prt::Group,
    name::AbstractString,
    data::Adjoint{T, SparseMatrixCSC{T, V}} where {T <: Number, V <: Integer};
    kwargs...,
) = write_impl(prt, name, parent(data), transposed=true; kwargs...)

function write_impl(parent::Group, name::AbstractString, ::Nothing; kwargs...)
    dset = write_empty(parent, name, Float32)
    write_attribute(dset, "encoding-type", "null")
    write_attribute(dset, "encoding-version", "0.1.0")
end
