abstract type AbstractMuData end

"""
A multimodal data object that stores collections of [`AnnData`](@ref) objects.

# Constructor
```julia
MuData(;
    mod::Union{AbstractDict{<:AbstractString, AnnData}, Nothing}=nothing,
    obs::Union{DataFrame, Nothing}=nothing,
    obs_names::Union{AbstractVector{<:AbstractString}, Nothing}=nothing,
    var::Union{DataFrame, Nothing}=nothing,
    var_names::Union{AbstractVector{<:AbstractString}, Nothing}=nothing,
    obsm::Union{AbstractDict{<:AbstractString, <:Union{<:AbstractArray{<:Number}, DataFrame}}, Nothing}=nothing,
    varm::Union{AbstractDict{<:AbstractString, <:Union{<:AbstractArray{<:Number}, DataFrame}}, Nothing}=nothing,
    obsp::Union{AbstractDict{<:AbstractString, <:AbstractMatrix{<:Number}}, Nothing}=nothing,
    varp::Union{AbstractDict{<:AbstractString, <:AbstractMatrix{<:Number}}, Nothing}=nothing,
    obsmap::Union{AbstractDict{<:AbstractString, <:AbstractVector{<:Integer}}, Nothing}=nothing,
    varmap::Union{AbstractDict{<:AbstractString, <:AbstractVector{<:Integer}}, Nothing}=nothing,
    uns::Union{AbstractDict{<:AbstractString, <:Any}, Nothing}=nothing,
    axis::Union{Integer, Nothing}=nothing,
)
```

# Keyword arguments / fields of the object
- `mod`: A dictionary of [`AnnData`](@ref) objects.
- `obs`: A [`DataFrame`](@extref DataFrames.DataFrame) with observation-level metadata.
- `obs_names`: A vector of observation names (identifiers). The names correspond to `obs_names`
  of the [`AnnData`](@ref) objects.
- `var`: A [`DataFrame`](@extref DataFrames.DataFrame) with variable-level metadata
- `var_names`: A vector of variable names (identifiers). The names correspond to `var_names`
  of the [`AnnData`](@ref) objects.
- `obsm`: Dictionary of observation-level metadata.
- `varm`: Dictionary of variable-level metadata.
- `obsp`: Dictionary of pairwise observation-level metadata. Each element of `obsp` is a square matrix.
- `varp`: Dictionary of pairwise variable-level metadata. Each element of `varp` is a square matrix.
- `obsmap`: Dictionary with one integer vector for each modality. The vectors contain for each
  observation in the MuData object the index of corresponding observation in the respective [`AnnData`](@ref)
  object, or 0 if the observation is not present. This argument to the constructor should generally not be
  required unless you know what you're doing.
- `varmap`: Dictionary with one integer vector for each modality. The vectors contain for each
  variable in the MuData object the index of the corresponding variable in the respective [`AnnData`](@ref)
  object, or 0 if the observation is not present. This argument to the constructor should generally not be
  required unless you know what you're doing.
- `uns`: Dictionary with unstructured metadata.
- `axis`: Axis of the object. `axis=1` (default) indicates sharing of observations, each [`AnnData`](@ref)
  object is treated as a separate modality with no overlapping variables. `axis=2` indicates sharing of
  variables, each [`AnnData`](@ref) is treated as a dataset with no overlapping observations. `axis=0`
  indicates sharing of both observations and variables, useful when the different [`AnnData`](@ref) objects
  are subsets of the same dataset.
"""
mutable struct MuData <: AbstractMuData
    file::Union{HDF5.File, ZGroup, Nothing}
    mod::OrderedDict{String, AnnData}

    obs::DataFrame
    obs_names::Index{<:AbstractString}
    obsm::StrAlignedMapping{Tuple{1 => 1}, MuData}
    obsp::StrAlignedMapping{Tuple{1 => 1, 2 => 1}, MuData, false}
    obsmap::StrAlignedMapping{Tuple{1 => 1}, MuData, false}

    var::DataFrame
    var_names::Index{<:AbstractString}
    varm::StrAlignedMapping{Tuple{1 => 2}, MuData}
    varp::StrAlignedMapping{Tuple{1 => 2, 2 => 2}, MuData, false}
    varmap::StrAlignedMapping{Tuple{1 => 2}, MuData, false}

    uns::Dict{<:AbstractString, <:Any}

    axis::UInt8

    function MuData(file::Group, backed=false, checkversion=true)
        if checkversion
            if !has_attribute(file, "encoding-type")
                @warn "This file was not created by muon, we can't guarantee that everything will work correctly"
            elseif lowercase(read_attribute(file, "encoding-type")) != "mudata"
                error("This file does not appear to hold a MuData object")
            end
        end

        mdata = new(backed ? file : nothing)

        # this needs to go first because it's used by size() and size()
        # is used for dimensionalty checks
        obs = read_auto(file["obs"])
        obs_names_col = metadata(obs, "index")
        deletemetadata!(obs, "index")
        mdata.obs = obs[!, Not(obs_names_col)]
        setfield!(mdata, :obs_names, Index(obs[!, obs_names_col]))

        var = read_auto(file["var"])
        var_names_col = metadata(var, "index")
        deletemetadata!(var, "index")
        mdata.var = var[!, Not(var_names_col)]
        setfield!(mdata, :var_names, Index(var[!, var_names_col]))

        # Observations
        mdata.obsm =
            StrAlignedMapping{Tuple{1 => 1}}(mdata, haskey(file, "obsm") ? read_dict_of_mixed(file["obsm"]) : nothing)
        mdata.obsp = StrAlignedMapping{Tuple{1 => 1, 2 => 1}, false}(
            mdata,
            haskey(file, "obsp") ? read_dict_of_mixed(file["obsp"]) : nothing,
        )
        mdata.obsmap = StrAlignedMapping{Tuple{1 => 1}, false}(
            mdata,
            haskey(file, "obsmap") ? read_dict_of_mixed(file["obsmap"]) : nothing,
        )

        # Variables
        mdata.varm =
            StrAlignedMapping{Tuple{1 => 2}}(mdata, haskey(file, "varm") ? read_dict_of_mixed(file["varm"]) : nothing)
        mdata.varp = StrAlignedMapping{Tuple{1 => 2, 2 => 2}, false}(
            mdata,
            haskey(file, "varp") ? read_dict_of_mixed(file["varp"]) : nothing,
        )
        mdata.varmap = StrAlignedMapping{Tuple{1 => 2}, false}(
            mdata,
            haskey(file, "varmap") ? read_dict_of_mixed(file["varmap"]) : nothing,
        )

        # unstructured
        mdata.uns = haskey(file, "uns") ? read_dict_of_mixed(file["uns"]) : Dict{String, Any}()

        mdata.axis = has_attribute(file, "axis") ? read_attribute(file, "axis") + 0x1 : 0x1

        # Modalities
        mdata.mod = OrderedDict{String, AnnData}()
        mods = keys(file["mod"])

        if has_attribute(file["mod"], "mod-order")
            mod_order = read_attribute(file["mod"], "mod-order")
            if issubset(mods, mod_order)
                for modality ∈ mod_order
                    mdata.mod[modality] = AnnData(file["mod"][modality], backed, checkversion)
                end
                return update!(mdata)
            else
                @warn "Modality order attribute has some of the modalities missing and will be ignored"
            end
        end

        # no mod-order or not all modalities are in mod-order (then mod-order is ignored)
        for modality ∈ mods
            mdata.mod[modality] = AnnData(file["mod"][modality], backed, checkversion)
        end
        return update!(mdata)
    end

    function MuData(;
        mod::Union{AbstractDict{<:AbstractString, AnnData}, Nothing}=nothing,
        obs::Union{DataFrame, Nothing}=nothing,
        obs_names::Union{AbstractVector{<:AbstractString}, Nothing}=nothing,
        var::Union{DataFrame, Nothing}=nothing,
        var_names::Union{AbstractVector{<:AbstractString}, Nothing}=nothing,
        obsm::Union{AbstractDict{<:AbstractString, <:Union{AbstractArray{<:Number}, DataFrame}}, Nothing}=nothing,
        varm::Union{AbstractDict{<:AbstractString, <:Union{AbstractArray{<:Number}, DataFrame}}, Nothing}=nothing,
        obsp::Union{AbstractDict{<:AbstractString, <:AbstractMatrix{<:Number}}, Nothing}=nothing,
        varp::Union{AbstractDict{<:AbstractString, <:AbstractMatrix{<:Number}}, Nothing}=nothing,
        obsmap::Union{AbstractDict{<:AbstractString, <:AbstractVector{<:Integer}}, Nothing}=nothing,
        varmap::Union{AbstractDict{<:AbstractString, <:AbstractVector{<:Integer}}, Nothing}=nothing,
        uns::Union{AbstractDict{<:AbstractString, <:Any}, Nothing}=nothing,
        axis::Union{Integer, Nothing}=nothing,
        do_update=true,
    )
        mdata = new(nothing, OrderedDict{String, AnnData}())
        if !isnothing(mod)
            merge!(mdata.mod, mod)
        end

        mdata.obs = isnothing(obs) ? DataFrame() : obs
        setfield!(mdata, :obs_names, isnothing(obs_names) ? Index(String[]) : Index(obs_names))
        mdata.var = isnothing(var) ? DataFrame() : var
        setfield!(mdata, :var_names, isnothing(var_names) ? Index(String[]) : Index(var_names))

        mdata.obsm = StrAlignedMapping{Tuple{1 => 1}}(mdata, obsm)
        mdata.varm = StrAlignedMapping{Tuple{1 => 2}}(mdata, varm)
        mdata.obsp = StrAlignedMapping{Tuple{1 => 1, 2 => 1}, false}(mdata, obsp)
        mdata.varp = StrAlignedMapping{Tuple{1 => 2, 2 => 2}, false}(mdata, varp)
        mdata.obsmap = StrAlignedMapping{Tuple{1 => 1}, false}(mdata, obsmap)
        mdata.varmap = StrAlignedMapping{Tuple{1 => 2}, false}(mdata, varmap)
        mdata.uns = isnothing(uns) ? Dict{String, Any}() : uns
        mdata.axis = isnothing(axis) ? 0x1 : axis

        if do_update
            update!(mdata)
        end
        return mdata
    end
end

file(mu::MuData) = mu.file

"""
    readh5mu(filename::AbstractString; backed=false)::MuData

Read a [`MuData`](@ref) object stored in an `h5mu` file.

In `backed` mode, matrices `X` and `layers` for each modality are not read into memory, but are
instead represented by proxy objects reading the required matrix elements from disk upon access.

See also [`readzarrmu`](@ref), [`writeh5mu`](@ref), [`writezarrmu`](@ref), [`isbacked`](@ref).
"""
function readh5mu(filename::AbstractString; backed=false)
    filename = abspath(filename) # this gets stored in the HDF5 objects for backed datasets
    if String(read(filename, 6)) != "MuData"
        if HDF5.ishdf5(filename)
            @warn "The HDF5 file was not created by muon, we can't guarantee that everything will work correctly"
        else
            error("The file is not an HDF5 file")
        end
    end
    if !backed
        fid = h5open(filename, "r")
    else
        fid = h5open(filename, "r+")
    end
    local mdata
    try
        mdata = MuData(fid, backed, false)
    catch e
        close(fid)
        rethrow()
    end
    if !backed
        close(fid)
    end
    return mdata
end

"""
    readzarr(filename::AbstractString; backed=false)::MuData

Read a [`MuData`](@ref) object stored in a Zarr file.

In `backed` mode, matrices `X` and `layers` for each modality are not read into memory, but are
instead represented by proxy objects reading the required matrix elements from disk upon access.

See also [`readh5mu`](@ref), [`writeh5mu`](@ref), [`writezarrmu`](@ref), [`isbacked`](@ref).
"""
function readzarrmu(filename::AbstractString; backed=false)
    filename = abspath(filename) # this gets stored in the Zarr objects for backed datasets
    if !backed
        fid = zopen(filename, "r")
    else
        fid = zopen(filename, "r+")
    end
    local mdata
    try
        mdata = MuData(fid, backed, true)
    catch e
        close(fid)
        rethrow()
    end
    if !backed
        close(fid)
    end
    return mdata
end

"""
    writeh5mu(filename::AbstractString, mudata::AbstractMuData; compress::UInt8=0x9)

Write a [`MuData`](@ref) object to disk using the h5mu format (HDF5 with a particular structure).

`compress` indicates the level of compression to apply, from 0 (no compression) to 9 (highest compression).

See also [`writezarrmu`](@ref), [`readh5mu`](@ref), [`readzarrmu`](@ref).
"""
function writeh5mu(filename::AbstractString, mudata::AbstractMuData; compress::UInt8=0x9)
    filename = abspath(filename)
    if isnothing(file(mudata)) || filename != HDF5.filename(file(mudata))
        hfile = h5open(filename, "w", userblock=512)
        try
            write(hfile, mudata, compress=compress)
            close(hfile)
            hfile = open(filename, "r+")
            write(hfile, "MuData (format-version=$MUDATAVERSION;creator=$NAME;creator-version=$VERSION)")
        finally
            close(hfile)
        end
    else
        write(mudata, compress=compress)
    end
    return nothing
end

"""
    writezarrmu(filename::AbstractString, mudata::AbstractMuData; compress::UInt8=0x9, zarr_format::Union{<:Integer, ZarrCore.ZarrFormat}=2)

Write a [`MuData`](@ref) object to disk using the Zarr format.

`compress` indicates the level of compression to apply, from 0 (no compression) to 9 (highest compression).
`zarr_format` indicates the Zarr format version to use. Only supports 2 and 3. Ignored when updating backed MuData objects.

See also [`writeh5mu`](@ref), [`readh5mu`](@ref), [`readzarrmu`](@ref).
"""
function writezarrmu(
    filename::AbstractString,
    mudata::AbstractMuData;
    compress::UInt8=0x9,
    zarr_format::Union{<:Integer, ZarrCore.ZarrFormat}=2,
)
    filename = abspath(filename)
    if isnothing(file(mudata)) || filename != zarr_filename(file(mudata))
        rm(filename, force=true, recursive=true)
        zfile = zgroup(Zarr.storefromstring(filename, true)..., zarr_format)
        write(zfile, mudata, compress=compress)
    else
        write(mudata, compress=compress)
    end
    return nothing
end

function Base.write(parent::Group, mudata::AbstractMuData; compress::UInt8=0x9)
    write_attribute(parent, "encoding-type", "mudata")
    write_attribute(parent, "encoding-version", string(MUDATAVERSION))
    write_attribute(parent, "encoder", NAME)
    write_attribute(parent, "encoder-version", string(VERSION))
    if parent === file(mudata)
        write(mudata, compress=compress)
    else
        g = create_group(parent, "mod")
        for (mod, adata) ∈ mudata.mod
            write(g, mod, adata, compress=compress)
        end
        write_metadata(parent, mudata, compress=compress)
        write_attribute(g, "mod-order", collect(keys(mudata.mod)))
    end
end

function Base.write(mudata::AbstractMuData; compress::UInt8=0x9)
    if !isbacked(mudata)
        error("mudata is not backed, need somewhere to write to")
    end
    for adata ∈ values(mudata.mod)
        write(adata, compress=compress)
    end
    write_metadata(mudata.file, mudata, compress=compress)
end

function write_metadata(parent::Group, mudata::AbstractMuData; compress::UInt8=0x9)
    invoke(write_metadata, Tuple{Group, Union{<:AbstractAnnData, <:AbstractMuData}}, parent, mudata, compress=compress)
    write_attr(parent, "obsmap", mudata.obsmap, compress=compress)
    write_attr(parent, "varmap", mudata.varmap, compress=compress)
    write_attribute(parent, "axis", mudata.axis - 0x1)
end

# FileIO support
FileIO.load(f::FileIO.File{FileIO.format"h5mu"}; backed::Bool=false) = readh5mu(filename(f), backed=backed)
FileIO.save(f::FileIO.File{FileIO.format"h5mu"}, data::AbstractMuData; compress::UInt8=0x9) =
    writeh5mu(filename(f), data, compress=compress)

Base.size(mdata::AbstractMuData) = (length(mdata.obs_names), length(mdata.var_names))
Base.size(mdata::AbstractMuData, d::Integer) = size(mdata)[d]

"""
    getindex(mdata::AbstractMuData, modality::Union{AbstractString, Symbol})::AnnData

Get a modality from `mdata`.
"""
Base.getindex(mdata::AbstractMuData, modality::Symbol) = mdata.mod[string(modality)]
Base.getindex(mdata::AbstractMuData, modality::AbstractString) = mdata.mod[modality]

"""
    setindex!(mdata::AbstractMuData, ad::AnnData, key::Union{AbstractString, Symbol})

Insert or overwrite a modality in `mdata`.
"""
Base.setindex!(mdata::MuData, ad::AnnData, key::AbstractString) = setindex!(mdata.mod, ad, key)
Base.setindex!(mdata::MuData, ad::AnnData, key::Symbol) = setindex!(mdata.mod, ad, string(key))

function Base.getindex(
    mdata::AbstractMuData,
    I::Union{OrdinalRange, Colon, AbstractVector{<:Integer}, AbstractVector{<:AbstractString}, Number, AbstractString},
    J::Union{OrdinalRange, Colon, AbstractVector{<:Integer}, AbstractVector{<:AbstractString}, Number, AbstractString},
)
    @boundscheck checkbounds(mdata, I, J)
    i, j = convertidx(I, mdata.obs_names), convertidx(J, mdata.var_names)
    @inbounds newmu = MuData(
        mod=OrderedDict{String, AnnData}(
            k => ad[getadidx(i, vec(mdata.obsmap[k])), getadidx(j, vec(mdata.varmap[k]))] for (k, ad) ∈ mdata.mod
        ),
        obs=isempty(mdata.obs) ? nothing : mdata.obs[i, :],
        obs_names=mdata.obs_names[i],
        var=isempty(mdata.var) ? nothing : mdata.var[j, :],
        var_names=mdata.var_names[j],
        uns=deepcopy(mdata.uns),
        do_update=false,
    )
    copy_subset(mdata.obsm, newmu.obsm, i, j)
    copy_subset(mdata.varm, newmu.varm, i, j)
    copy_subset(mdata.obsp, newmu.obsp, i, j)
    copy_subset(mdata.varp, newmu.varp, i, j)
    copy_subset(mdata.obsmap, newmu.obsmap, i, j)
    copy_subset(mdata.varmap, newmu.varmap, i, j)

    for mod ∈ keys(mdata.mod)
        adjustmap!(vec(newmu.obsmap[mod]), i)
        adjustmap!(vec(newmu.varmap[mod]), j)
    end
    return newmu
end

getadidx(I::Colon, ref::AbstractVector{<:Unsigned}, reduce_memory=false) = I
getadidx(I::OrdinalRange, ref::AbstractVector{<:Unsigned}, reduce_memory=false) = filter(>(0x0), ref[I])
function getadidx(I::AbstractVector{<:Integer}, ref::AbstractVector{<:Unsigned}, reduce_memory=false)
    J = filter(>(0x0), ref[I])
    if reduce_memory && length(J) > 0
        diff = J[end] - J[1]
        if abs(diff) + 1 == length(J)
            return diff >= 0 ? (J[1]:J[end]) : (J[end]:-1:J[1])
        end
        diffs = unique(J[2:end] .- J[1:(end - 1)])
        if length(diffs) == 1
            return diffs[1] == 1 ? (J[1]:J[end]) : (J[1]:diffs[1]:J[end])
        end
    end
    return J
end
getadidx(I::Number, ref::AbstractVector{<:Unsigned}, reduce_memory=false) = getadidx([I], ref, reduce_memory)

adjustmap!(map::AbstractVector{<:Unsigned}, I::Colon) = map
function adjustmap!(map::AbstractVector{<:Unsigned}, I::Union{Integer, AbstractVector{<:Integer}, OrdinalRange})
    nz = findall(map .> 0x0)
    map[nz] .= 1:length(nz)
    return map
end

function Base.show(io::IO, mdata::AbstractMuData)
    compact = get(io, :compact, false)
    repr = """$(typeof(mdata).name.name) object $(size(mdata)[1]) \u2715 $(size(mdata)[2])"""
    for (name, adata) ∈ mdata.mod
        repr *= """\n\u2514 $(name)"""
        repr *= """\n  $(typeof(adata).name.name) object $(size(adata)[1]) \u2715 $(size(adata)[2])"""
    end
    print(io, repr)
end

function Base.show(io::IO, ::MIME"text/plain", mdata::AbstractMuData)
    show(io, mdata)
end

function _verify_global_df(mdata::MuData, attr::Symbol, axis::UInt8)
    globaldata = copy(getproperty(mdata, attr), copycols=false)
    if nrow(globaldata) == 0 && size(mdata, axis) > 0 # no data, but possibly some columns. insertcols throws an exception in this case since the new column is longer than the dataframe
        if ncol(globaldata) > 0
            @warn "mdata.$attr is empty, but has columns. You probably tried to broadcast a scalar to an empty .$attr. Dropping empty columns..."
        end
        globaldata = DataFrame() # no data, so dropping the empty columns
    elseif (n_missing_rows = size(mdata, axis) - nrow(globaldata)) > 0
        @warn "mdata.$attr has less rows than it should. You probably assigned a column with the wrong length to an empty .$attr. Filling up with missing..."
        newdf = DataFrame((colname => Fill(missing, n_missing_rows) for colname ∈ names(globaldata))...)
        globaldata = vcat(globaldata, newdf)
    elseif n_missing_rows < 0
        @warn "mdata.$attr has more rows than it should. You probably assigned a column with the wrong length to an empty .$attr. Subsetting to the first $(size(mdata, axis)) rows..."
        keepat!(globaldata, 1:size(mdata, axis))
    end
    return globaldata
end

function _update_attr!(mdata::MuData, attr::Symbol, axis::UInt8)
    namesattr = Symbol("$(attr)_names")
    mattr = Symbol("$(attr)m")
    mapattr = Symbol("$(attr)map")

    map = getproperty(mdata, mapattr)
    old_rownames = getproperty(mdata, namesattr)

    dupidx = Dict(mod => index_duplicates(getproperty(ad, namesattr)) for (mod, ad) ∈ mdata.mod)
    have_duplicates = !allunique(old_rownames)
    for (mod, dups) ∈ dupidx, (mod2, ad) ∈ mdata.mod
        if mod != mod2
            mask = dups .> 0
            have_duplicates || (have_duplicates = any(mask))
            if any(view(getproperty(mdata.mod[mod], namesattr), mask) .∈ (getproperty(ad, namesattr),))
                @warn "Duplicated $namesattr should not be present in different modalities due to the ambiguity that leads to."
                break
            end
        end
    end

    idxcol, dupidxcol, rowcol, sourcecol = find_unique_colnames(mdata, attr, 0x4)
    globaldata = _verify_global_df(mdata, attr, axis)
    globaldata = insertcols!(globaldata, idxcol => old_rownames)

    dfs = (
        DataFrame(
            idxcol => getproperty(ad, namesattr),
            (have_duplicates ? (dupidxcol => dupidx[mod],) : ())...,
            mod * ":" * rowcol => 1:length(getproperty(ad, namesattr)),
        ) for (mod, ad) ∈ mdata.mod
    )

    if length(dfs) == 1
        data_mod = iterate(dfs)[1]
    else
        data_mod =
            axis == mdata.axis || mdata.axis == 0x0 ?
            outerjoin(dfs..., on=have_duplicates ? [idxcol, dupidxcol] : idxcol, order=:left, makeunique=false) :
            vcat(dfs..., cols=:union)
        transform!(
            data_mod,
            (mod * ":" * rowcol => x -> coalesce.(x, 0x0) for mod ∈ keys(mdata.mod))...,
            renamecols=false,
        )
    end
    have_duplicates && select!(data_mod, Not(dupidxcol))
    globalcols = [idxcol]
    for (mod, ad) ∈ mdata.mod
        colname = mod * ":" * rowcol
        if haskey(map, mod)
            modmap = vec(map[mod])
            modmask = modmap .> 0x0
            # only use unchanged modalities for ordering
            if sum(modmask) == size(ad, axis) && getproperty(ad, namesattr)[modmap[modmask]] == old_rownames[modmask]
                globaldata[!, colname] = vec(map[mod])
                push!(globalcols, colname)
            end
        end
    end
    if have_duplicates && ncol(globaldata) > 1 + length(globalcols)
        if length(globalcols) == 0 && !allunique(old_rownames)
            @warn "$namesattr is not unique, global $attr is present, and $mapattr is empty. \
                    The update() is not well-defined, verify if global $attr map to the correct modality-specific $attr."
        end
        globaldata[!, dupidxcol] = index_duplicates(old_rownames)
        data_mod[!, dupidxcol] = index_duplicates(data_mod[!, idxcol])
        push!(globalcols, dupidxcol)
    end

    if axis == mdata.axis ||
       mdata.axis == 0 ||
       size(globaldata, 1) != size(data_mod, 1) ||
       keys(mdata.mod) != keys(map) ||
       any(sum(map[modname] .> 0) != size(mod, axis) for (modname, mod) ∈ mdata.mod)
        order = :right # right order to keep the old ordering as much as possible
    else
        order = :left # attr_names renamed in modality on non-shared axis
        globaldata[!, rowcol] = 1:size(globaldata, 1)
    end
    data_mod = outerjoin(data_mod, globaldata, on=globalcols, order=order, source=sourcecol)

    deleted_rows = data_mod[!, sourcecol] .== "right_only"
    kept_rows = data_mod[!, sourcecol] .== "both"
    new_rows = (data_mod[!, sourcecol] .== "left_only")
    old_kept_rows = columnindex(data_mod, rowcol) > 0 ? data_mod[!, rowcol] : kept_rows
    data_mod = data_mod[.~deleted_rows, :]

    rownames = Index(data_mod[!, idxcol])

    if !allunique(rownames)
        @warn "$namesattr are not unique. To make them unique, call $(namesattr)_make_unique!"
        if mdata.axis == 0x0
            @warn "Behavior is not defined with axis=0, $namesattr need to be made unique first."
        end
    end

    setfield!(mdata, namesattr, rownames)
    empty!(map)
    attrm = getproperty(mdata, mattr)
    for mod ∈ keys(mdata.mod)
        colname = mod * ":" * rowcol
        adindices = data_mod[!, colname]
        cmap = convert(Vector{minimum_unsigned_type_for_n(maximum(adindices))}, adindices)
        map[mod] = cmap
        attrm[mod] = cmap .> 0
        select!(data_mod, Not(colname))
    end
    select!(data_mod, names(data_mod) .∉ ((idxcol, dupidxcol, sourcecol, rowcol),))
    setproperty!(mdata, attr, disallowmissing!(data_mod, error=false))

    n_kept_rows = sum(kept_rows)
    n_new_rows = sum(new_rows)
    n_deleted_rows = sum(deleted_rows)

    old_kept_rows = old_kept_rows[.~new_rows]
    need_reorder = false
    if Missing <: eltype(old_kept_rows)
        old_kept_rows = convert(Vector{nonmissingtype(eltype(old_kept_rows))}, old_kept_rows)
        need_reorder = old_kept_rows != 1:length(old_kept_rows)
    end

    # kept rows have the same ordering as before => no need to reorder anything
    if length(rownames) != length(old_rownames) ||
       n_kept_rows != length(old_rownames) ||
       columnindex(data_mod, rowcol) > 0 ||
       need_reorder
        if !(
            n_new_rows == 0 # filtered or reordered
            ||
            n_kept_rows == length(old_rownames) # new rows only
            ||
            length(rownames) == length(old_rownames) # renamed (since n_new_rows > 0 and n_kept_rows < length(old_rownames))
            ||
            (axis == 0x3 - mdata.axis && length(rownames) > length(old_rownames)) # new modality added and concatenated
        )
            throw(
                InvalidStateException(
                    "$namesattr seem to have been renamed and filtered at the same time. \
                     There is no way to restore the order. The MuData object has to be re-created \
                     from these modalities:\n  mdata1 = MuData(mdata.mod)",
                    :renamed_and_filtered,
                ),
            )
        end

        @inbounds for (k, v) ∈ attrm
            if !haskey(mdata.mod, k)
                ellipsis::Union{Colon, EllipsisNotation.Ellipsis} = ..
                if n_new_rows > 0
                    chunk::Union{Fill{Missing, ndims(v)}, DataFrame} = Fill(missing, n_new_rows, size(v)[2:end]...)
                    if isa(v, DataFrame)
                        chunk = DataFrame(chunk, names(v))
                        ellipsis = (:) # EllipsisNotation.jl doesn't work with DataFrames
                    end
                    @views attrm[k] = vcat(v[old_kept_rows, ellipsis], chunk)
                elseif n_deleted_rows > 0 || need_reorder
                    @views attrm[k] = v[old_kept_rows, ellipsis]
                end
            end
        end

        attrp = getproperty(mdata, Symbol("$(attr)p"))
        if n_new_rows > 0
            @inbounds for (k, v) ∈ attrp
                topright = Fill(missing, n_kept_rows, n_new_rows, size(v)[3:end]...)
                bottomleft = Fill(missing, n_new_rows, n_kept_rows, size(v)[3:end]...)
                bottomright = Fill(missing, n_new_rows, n_new_rows, size(v)[3:end]...)
                @views attrp[k] = hvcat(2, v[old_kept_rows, old_kept_rows], topright, bottomleft, bottomright)
            end
        elseif n_deleted_rows > 0 || need_reorder
            @inbounds for (k, v) ∈ attrp
                attrp[k] = v[old_kept_rows, old_kept_rows]
            end
        end
    end

    if get_option("pull_on_update")
        _pull_attr!(mdata, attr, axis)
    end
    return mdata
end

@enum ModColumnClass::UInt8 mod_column_common mod_column_unique mod_column_nonunique
function _pull_attr!(
    mdata::MuData,
    attr::Symbol,
    axis::UInt8,
    columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
    mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing;
    common::Union{Bool, Nothing}=nothing,
    join_common::Bool,
    nonunique::Union{Bool, Nothing}=nothing,
    join_nonunique::Bool=false,
    unique::Union{Bool, Nothing}=nothing,
    prefix_unique::Bool=true,
    drop::Bool=false,
    only_drop::Bool=false,
) where {N, M}
    args = Base.@locals
    if !isnothing(columns)
        for arg ∈ (:common, :nonunique, :unique)
            if !isnothing(args[arg])
                @warn "Both columns and $arg given. Columns take precedence, $arg will be ignored."
            end
        end
        common = true
        nonunique = true
        unique = true
        if isa(columns, AbstractString)
            columns = (columns,)
        end
    else
        isnothing(common) && (common = true)
        isnothing(nonunique) && (nonunique = true)
        isnothing(unique) && (unique = true)
    end
    if (axis == mdata.axis || mdata.axis == 0) && (join_common || join_nonunique)
        throw(ArgumentError("Cannot join columns with the same name for shared $(attr)_names"))
    end
    if !isnothing(mods)
        if isa(mods, AbstractString)
            mods = (mods,)
        end
        if !all(haskey.((mdata.mod,), mods))
            throw(ArgumentError("Not all requested modalities are present in the MuData object"))
        end
    end
    if only_drop
        drop = true
    end

    cols = Dict{String, Vector{String}}()
    fullcntr = counter(String)
    filteredcntr = counter(String)
    for (mod, ad) ∈ mdata.mod
        modcols = String[]
        for colname ∈ names(getproperty(ad, attr))
            inc!(fullcntr, colname)
            if (isnothing(mods) || mod ∈ mods) && (isnothing(columns) || "$mod:$colname" ∈ columns || colname ∈ columns)
                push!(modcols, colname)
                inc!(filteredcntr, colname)
            end
        end
        cols[mod] = modcols
    end

    attrmap = getproperty(mdata, Symbol("$(attr)map"))
    globaldf = _verify_global_df(mdata, attr, axis)
    (fake_col,) = find_unique_colnames(mdata, attr, 0x1)
    if isempty(globaldf)
        globaldf[:, fake_col] = Fill(missing, size(mdata, axis))
    end
    for (mod, ad) ∈ mdata.mod
        if isnothing(mods) || mod ∈ mods
            modcols = map(col -> (name=col, class=if fullcntr[col] == length(mdata.mod)
                mod_column_common
            elseif fullcntr[col] == 1
                mod_column_unique
            else
                mod_column_nonunique
            end), cols[mod])
            filter!(
                col ->
                    common && col.class == mod_column_common ||
                    nonunique && col.class == mod_column_nonunique ||
                    unique && col.class == mod_column_unique,
                modcols,
            )
            modmap = vec(attrmap[mod])
            mask = modmap .> 0
            if drop
                select!(getproperty(mod, attr), Not(modcols))
            end
            if !only_drop && length(modcols) > 0
                @views moddf = select(getproperty(ad, attr), map(x -> x.name, modcols), copycols=false)[modmap[mask], :]
                rename!(
                    moddf,
                    [
                        (
                            join_common && col.class == mod_column_common ||
                            join_nonunique && col.class == mod_column_nonunique ||
                            !prefix_unique && col.class == mod_column_unique
                        ) && filteredcntr[col.name] == fullcntr[col.name] ? col.name : "$mod:$(col.name)" for
                        col ∈ modcols
                    ],
                )

                globalsubdf = @view globaldf[mask, :]
                for (colname, col) ∈ zip(names(moddf), eachcol(moddf))
                    if columnindex(globalsubdf, colname) > 0
                        globalsubdf[:, colname] .= coalesce.(col, globalsubdf[!, colname])
                    else
                        globalsubdf[:, colname] = col
                    end
                end
            end
        end
    end
    select!(globaldf, names(globaldf) .!= fake_col)
    setproperty!(mdata, attr, globaldf)
    return mdata
end

function _push_attr!(
    mdata::MuData,
    attr::Symbol,
    axis::UInt8,
    columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
    mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing;
    common::Union{Bool, Nothing}=nothing,
    prefixed::Union{Bool, Nothing}=nothing,
    drop::Bool=false,
    only_drop::Bool=false,
) where {N, M}
    args = Base.@locals
    if !isnothing(columns)
        for arg ∈ (:common, :prefixed)
            if !isnothing(args[arg])
                @warn "Both columns and $arg given. Columns take precedence, $arg will be ignored."
            end
        end
        if isa(columns, AbstractString)
            columns = (columns,)
        end
    else
        isnothing(common) && (common = true)
        isnothing(prefixed) && (prefixed = true)
    end
    if !isnothing(mods)
        if isa(mods, AbstractString)
            mods = (mods,)
        end
        if !all(haskey.((mdata.mod,), mods))
            throw(ArgumentError("Not all requested modalities are present in the MuData object."))
        end
    end
    if only_drop
        drop = true
    end

    df = _verify_global_df(mdata, attr, axis)
    cols = Vector{@NamedTuple{name::String, derived_name::String, prefix::Union{String, Nothing}}}()
    for colname ∈ names(df)
        splitname = split(colname, ":", limit=2)
        if (length(splitname) == 1 || !haskey(mdata.mod, splitname[1])) &&
           (isnothing(columns) && common || colname ∈ columns)
            push!(cols, (name=colname, derived_name=colname, prefix=nothing))
        elseif (isnothing(mods) || splitname[1] ∈ mods) && (isnothing(columns) && prefixed || splitname[2] ∈ columns)
            push!(cols, (name=colname, derived_name=splitname[2], prefix=splitname[1]))
        end
    end

    if length(cols) == 0
        return mdata
    end

    seen = Set{String}()
    for col ∈ cols
        if col.derived_name ∈ seen && col.derived_name == col.name
            throw(
                ArgumentError(
                    "Cannot push multiple columns with the same anme $(col.derived_name) with and without a modality prefix. \
                     You might have to explicitly specify the columns to push. \
                     In case there are columns with the same name with and without a modality prefix, \
                     this has to be resolved first.",
                ),
            )
        end
        push!(seen, col.derived_name)
    end

    attrmap = getproperty(mdata, Symbol("$(attr)map"))
    for (mod, ad) ∈ mdata.mod
        if !only_drop && (isnothing(mods) || mod ∈ mods)
            modmap = vec(attrmap[mod])
            mask = modmap .> 0
            cdf = df[mask, :]
            select!(cdf, (col.name => col.derived_name for col ∈ cols if isnothing(col.prefix) || col.prefix == mod)...)

            idx = Vector{eltype(modmap)}(undef, size(cdf, 1))
            @views idx[modmap[mask]] .= 1:size(cdf, 1)
            cdf = cdf[idx, :]

            moddf = getproperty(ad, attr)
            for (colname, col) ∈ zip(names(cdf), eachcol(cdf))
                if columnindex(moddf, colname) > 0
                    moddf[:, colname] .= coalesce.(col, moddf[!, colname])
                else
                    moddf[!, colname] = col
                end
            end
        end
    end
    if drop
        select!(df, Not(map(x -> x.name, cols)))
    end
    setproperty!(mdata, attr, df)
    return mdata
end

"""
    update_obs!(mdata::MuData)


Update the [`MuData`](@ref)'s `obs_names` and `obsmap` with information from all modalities.

See also [`update_var!`](@ref), [`update!`](@ref).
"""
update_obs!(mdata::MuData) = _update_attr!(mdata, :obs, 0x1)

"""
    update_var!(mdata::MuData)


Update the [`MuData`](@ref)'s `var_names` and `varmap` with information from all modalities.

See also [`update_obs!`](@ref), [`update!`](@ref).
"""
update_var!(mdata::MuData) = _update_attr!(mdata, :var, 0x2)

"""
    update!(mdata::MuData)

Update the [`MuData`](@ref) object with information from all modalities.

This function should be called after adding or removing modalities. It will update the [`MuData`](@ref)'s `obs_names` and
`var_names` as well as the `obsmap` and `varmap.

See also [`update_obs!`](@ref), [`update_var!`](@ref).
"""
function update!(mdata::MuData)
    update_obs!(mdata)
    update_var!(mdata)
    return mdata
end

"""
    pull_obs!(
        mdata::MuData;
        columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
        mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing,
        common::Union{Bool, Nothing}=nothing,
        join_common::Union{Bool, Nothing}=nothing,
        nonunique::Union{Bool, Nothing}=nothing,
        join_nonunique::Bool=false,
        unique::Union{Bool, Nothing}=nothing,
        prefix_unique::Bool=true,
        drop::Bool=false,
        only_drop::Bool=false,
    ) where {N, M}

Copy metadata from the `.obs` of the individual modalities to the global `.obs` of the [`MuData`](@ref) object,
overwriting or updating existing columns.

# Arguments
- `mdata`: The [`MuData`](@ref) object.
- `columns`: Columns to pull from the modalities. Pulls everything by default.
- `mods`: Modalities to pull from. Pull from all modalities by default.
- `common`: Whether to pull common columns. Common columns exist in all modalities. Cannot be used together with `columns`. Defaults to `true`.
- `join_common`: Whether to join common columns. Joined columns do not have a modality prefix. Defaults to `true` if `mdata.axis == 0x1`
  (shared `.obs`), `false` otherwise.
- `nonunique`: Whether to pull nonunique columns. Non-unique columns exist in at least two, but not all modalities. Cannot be used together
  with `columns`. Defaults to `true`.
- `join_nonunique`: Whether to join non-unique columns. Joined columns do not have a modality prefix.
- `unique`: Whether to pull unique columns. Unique columns exist in exactly one modality. Cannot be used together with `columns`. Defaults
  to `true`.
- `prefix_unique`: Whether to prefix unique columns with the modality name.
- `drop`: Whether to delete columns from the modalities after pulling.
- `only_drop`: Whether to only delete the columns from the modalities, but not actually pull them. Implies `drop=true`.

See also [`pull_var!`](@ref), [`push_obs!`](@ref), [`push_var!`](@ref).
"""
pull_obs!(
    mdata::MuData;
    columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
    mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing,
    common::Union{Bool, Nothing}=nothing,
    join_common::Union{Bool, Nothing}=nothing,
    nonunique::Union{Bool, Nothing}=nothing,
    join_nonunique::Bool=false,
    unique::Union{Bool, Nothing}=nothing,
    prefix_unique::Bool=true,
    drop::Bool=false,
    only_drop::Bool=false,
) where {N, M} = _pull_attr!(
    mdata,
    :obs,
    0x1,
    columns,
    mods,
    common=common,
    join_common=isnothing(join_common) ? mdata.axis == 0x2 : join_common,
    nonunique=nonunique,
    join_nonunique=join_nonunique,
    unique=unique,
    prefix_unique=prefix_unique,
    drop=drop,
    only_drop=only_drop,
)
"""
    pull_var!(
        mdata::MuData;
        columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
        mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing,
        common::Union{Bool, Nothing}=nothing,
        join_common::Union{Bool, Nothing}=nothing,
        nonunique::Union{Bool, Nothing}=nothing,
        join_nonunique::Bool=false,
        unique::Union{Bool, Nothing}=nothing,
        prefix_unique::Bool=true,
        drop::Bool=false,
        only_drop::Bool=false,
    ) where {N, M}

Copy metadata from the `.var` of the individual modalities to the global `.var` of the [`MuData`](@ref) object,
overwriting or updating existing columns.

# Arguments
- `mdata`: The [`MuData`](@ref) object.
- `columns`: Columns to pull from the modalities. Pulls everything by default.
- `mods`: Modalities to pull from. Pull from all modalities by default.
- `common`: Whether to pull common columns. Common columns exist in all modalities. Cannot be used together with `columns`. Defaults to `true`.
- `join_common`: Whether to join common columns. Joined columns do not have a modality prefix. Defaults to `true` if `mdata.axis == 0x1`
  (shared `.obs`), `false` otherwise.
- `nonunique`: Whether to pull nonunique columns. Non-unique columns exist in at least two, but not all modalities. Cannot be used together
  with `columns`. Defaults to `true`.
- `join_nonunique`: Whether to join non-unique columns. Joined columns do not have a modality prefix.
- `unique`: Whether to pull unique columns. Unique columns exist in exactly one modality. Cannot be used together with `columns`. Defaults
  to `true`.
- `prefix_unique`: Whether to prefix unique columns with the modality name.
- `drop`: Whether to delete columns from the modalities after pulling.
- `only_drop`: Whether to only delete the columns from the modalities, but not actually pull them. Implies `drop=true`.

See also [`pull_obs!`](@ref), [`push_obs!`](@ref), [`push_var!`](@ref).
"""
pull_var!(
    mdata::MuData;
    columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
    mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing,
    common::Union{Bool, Nothing}=nothing,
    join_common::Union{Bool, Nothing}=nothing,
    nonunique::Union{Bool, Nothing}=nothing,
    join_nonunique::Bool=false,
    unique::Union{Bool, Nothing}=nothing,
    prefix_unique::Bool=true,
    drop::Bool=false,
    only_drop::Bool=false,
) where {N, M} = _pull_attr!(
    mdata,
    :var,
    0x2,
    columns,
    mods,
    common=common,
    join_common=isnothing(join_common) ? mdata.axis == 0x1 : join_common,
    nonunique=nonunique,
    join_nonunique=join_nonunique,
    unique=unique,
    prefix_unique=prefix_unique,
    drop=drop,
    only_drop=only_drop,
)

"""
    push_obs!(
        mdata::MuData;
        columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
        mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing,
        common::Union{Bool, Nothing}=nothing,
        prefixed::Union{Bool, Nothing}=nothing,
        drop::Bool=false,
        only_drop::Bool=false,
    ) where {N, M}

Copy metadata from `mdata.obs` to the `.obs` of the individual modalities, overwriting existing columns.

# Arguments
- `mdata`: The [`MuData`](@ref) object.
- `columns`: Columns to push. Pushes everything by default.
- `mods`: Modalities to push to. Pushes to all modalities by default.
- `common`: Whether to push common columns. Common columns do not have modality prefixes. Cannot be used together with `columns`.
  Defaults to `true`.
- `prefixed`: Whether to push columns with a modality prefix. Only push to the respective modalities. Cannot be used together
  with `columns`. Defaults to `true`.
- `drop`: Whether to delete columns from `mdata.obs` after pushing.
- `only_drop`: Whether to only delete the columns from `mdata.obs`, but not actually push them. Implies `drop=true`.

See also [`push_var!`](@ref), [`pull_obs!`](@ref), [`pull_var!`](@ref).
"""
push_obs!(
    mdata::MuData;
    columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
    mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing,
    common::Union{Bool, Nothing}=nothing,
    prefixed::Union{Bool, Nothing}=nothing,
    drop::Bool=false,
    only_drop::Bool=false,
) where {N, M} =
    _push_attr!(mdata, :obs, 0x1, columns, mods, common=common, prefixed=prefixed, drop=drop, only_drop=only_drop)

"""
    push_var!(
        mdata::MuData;
        columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
        mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing,
        common::Union{Bool, Nothing}=nothing,
        prefixed::Union{Bool, Nothing}=nothing,
        drop::Bool=false,
        only_drop::Bool=false,
    ) where {N, M}

Copy metadata from `mdata.var` to the `.var` of the individual modalities, overwriting existing columns.

# Arguments
- `mdata`: The [`MuData`](@ref) object.
- `columns`: Columns to push. Pushes everything by default.
- `mods`: Modalities to push to. Pushes to all modalities by default.
- `common`: Whether to push common columns. Common columns do not have modality prefixes. Cannot be used together with `columns`.
  Defaults to `true`.
- `prefixed`: Whether to push columns with a modality prefix. Only push to the respective modalities. Cannot be used together
  with `columns`. Defaults to `true`.
- `drop`: Whether to delete columns from `mdata.obs` after pushing.
- `only_drop`: Whether to only delete the columns from `mdata.obs`, but not actually push them. Implies `drop=true`.

See also [`push_obs!`](@ref), [`pull_obs!`](@ref), [`pull_var!`](@ref).
"""
push_var!(
    mdata::MuData;
    columns::Union{AbstractVector{<:AbstractString}, NTuple{N, <:AbstractString}, AbstractString, Nothing}=nothing,
    mods::Union{AbstractVector{<:AbstractString}, NTuple{M, <:AbstractString}, AbstractString, Nothing}=nothing,
    common::Union{Bool, Nothing}=nothing,
    prefixed::Union{Bool, Nothing}=nothing,
    drop::Bool=false,
    only_drop::Bool=false,
) where {N, M} =
    _push_attr!(mdata, :var, 0x2, columns, mods, common=common, prefixed=prefixed, drop=drop, only_drop=only_drop)

mutable struct MuDataView{Ti, Tj} <: AbstractMuData
    parent::MuData
    I::Ti
    J::Tj

    mod::LittleDict{String, <:AnnDataView}
    obs::SubDataFrame
    obs_names::SubIndex{<:AbstractString}
    obsm::StrAlignedMappingView{Tuple{1 => 1}}
    obsp::StrAlignedMappingView{Tuple{1 => 1, 2 => 1}}
    obsmap::StrAlignedMapping{Tuple{1 => 1}, MuDataView{Ti, Tj}, false}

    var::SubDataFrame
    var_names::SubIndex{<:AbstractString}
    varm::StrAlignedMappingView{Tuple{1 => 2}}
    varp::StrAlignedMappingView{Tuple{1 => 2, 2 => 2}}
    varmap::StrAlignedMapping{Tuple{1 => 2}, MuDataView{Ti, Tj}, false}

    uns::Dict{<:AbstractString, <:Any}

    function MuDataView{Ti, Tj}(parent::MuData, I::Ti, J::Tj) where {Ti, Tj}
        mv = new(
            parent,
            I,
            J,
            freeze(
                OrderedDict(
                    m => view(ad, getadidx(I, vec(parent.obsmap[m]), true), getadidx(J, vec(parent.varmap[m]), true)) for (m, ad) ∈ parent.mod
                ),
            ),
        )

        mv.obs = view(parent.obs, nrow(parent.obs) > 0 ? I : (:), :)
        mv.obs_names = view(parent.obs_names, I)
        mv.obsm = view(parent.obsm, I)
        mv.obsp = view(parent.obsp, I, I)

        mv.var = view(parent.var, nrow(parent.var) > 0 ? J : (:), :)
        mv.var_names = view(parent.var_names, J)
        mv.varm = view(parent.varm, J)
        mv.varp = view(parent.varp, J, J)

        mv.obsmap = StrAlignedMapping{Tuple{1 => 1}, false}(mv)
        mv.varmap = StrAlignedMapping{Tuple{1 => 2}, false}(mv)
        copy_subset(parent.obsmap, mv.obsmap, I, J),
        copy_subset(parent.varmap, mv.varmap, I, J),
        for mod ∈ keys(mv.mod)
            adjustmap!(vec(mv.obsmap[mod]), I)
            adjustmap!(vec(mv.varmap[mod]), J)
        end
        mv.uns = parent.uns
        return mv
    end
end
MuDataView(parent::MuData, I::Ti, J::Tj) where {Ti, Tj} = MuDataView{Ti, Tj}(parent, I, J)

@inline function Base.view(
    mu::MuData,
    I::Union{OrdinalRange, Colon, AbstractVector{<:Integer}, AbstractVector{<:AbstractString}, Integer, AbstractString},
    J::Union{OrdinalRange, Colon, AbstractVector{<:Integer}, AbstractVector{<:AbstractString}, Integer, AbstractString},
)
    @boundscheck checkbounds(mu, I, J)
    i, j = convertidx(I, mu.obs_names), convertidx(J, mu.var_names)
    return MuDataView(mu, i, j)
end
function Base.view(
    mu::MuDataView,
    I::Union{OrdinalRange, Colon, AbstractVector{<:Integer}, AbstractVector{<:AbstractString}, Integer, AbstractString},
    J::Union{OrdinalRange, Colon, AbstractVector{<:Integer}, AbstractVector{<:AbstractString}, Integer, AbstractString},
)
    @boundscheck checkbounds(mu, I, J)
    i, j = Base.reindex(parentindices(mu), (convertidx(I, mu.obs_names), convertidx(J, mu.var_names)))
    return @inbounds view(parent(mu), i, j)
end

Base.parent(mu::MuData) = mu
Base.parent(mu::MuDataView) = mu.parent
Base.parentindices(mu::MuData) = axes(mu)
Base.parentindices(mu::MuDataView) = (mu.I, mu.J)
file(mu::MuDataView) = file(parent(mu))

"""
    obs_names_make_unique!(mdata::MuData, join='-')

Call `obs_names_make_unique!` for each modality.

If there are `obs_names` which are the same for multiple modalities, the modality name is prepended to al `obs_names`.

See also [`var_names_make_unique!(::MuData)`](@ref), [`obs_names_make_unique!(::AnnData)`](@ref), [`var_names_make_unique!(::AnnData)`](@ref)
"""
obs_names_make_unique!(mdata::MuData, join=('-')) = _attr_make_unique!(mdata, :obs, 0x1, join)

"""
    var_names_make_unique!(mdata::MuData, join='-')

Call `var_names_make_unique!` for each modality.

If there are `var_names` which are the same for multiple modalities, the modality name is prepended to al `var_names`.

See also [`obs_names_make_unique!(::MuData)`](@ref), [`obs_names_make_unique!(::AnnData)`](@ref), [`var_names_make_unique!(::AnnData)`](@ref)
"""
var_names_make_unique!(mdata::MuData, join=('-')) = _attr_make_unique!(mdata, :var, 0x2, join)

function _attr_make_unique!(mdata::MuData, attr::Symbol, axis::UInt8, join=('-'))
    if mdata.axis != 0x3 - axis
        throw(
            ArgumentError(
                "This operation is only supported on MuData objects with `axis=$(3 - axis)`. This MuData has `axis=$(mdata.axis)`.",
            ),
        )
    end
    namesattr = Symbol(string(attr) * "_names")

    for ad ∈ values(mdata.mod)
        _attr_make_unique!(ad, namesattr, join)
    end
    mods = collect(keys(mdata.mod))
    have_duplicates = false
    for i ∈ 1:(length(mods) - 1), j ∈ (i + 1):length(mods)
        if length(getproperty(mdata.mod[mods[i]], namesattr) ∩ getproperty(mdata.mod[mods[j]], namesattr)) > 0
            @warn "Modality names will be prepended to $(string(namesattr)) since there are identical $(string(namesattr)) in different modalities."
            have_duplicates = true
            break
        end
    end
    if have_duplicates
        for (modname, mod) ∈ mdata.mod
            getproperty(mod, namesattr) .= modname .* ":" .* getproperty(mod, namesattr)
        end
    end
    mod_sum = sum(size(a, axis) for a ∈ values(mdata.mod))
    if mod_sum != size(mdata, axis)
        _update_attr!(mdata, attr, axis)
    else
        new_names = Vector{String}(undef, size(mdata, axis))
        attrmap = getproperty(mdata, Symbol(string(attr) * "map"))
        for (modname, mod) ∈ mdata.mod
            modmap = vec(attrmap[modname])
            mask = modmap .> 0
            new_names[mask] = getproperty(mod, namesattr)[modmap[mask]]
        end
        setfield!(mdata, namesattr, Index(new_names))
    end
    return mdata
end

function _set_names!(mdata::MuData, attr::Symbol, axis::UInt8, names::AbstractVector{<:AbstractString})
    namesattr = Symbol(string(attr) * "_names")
    if axis != mdata.axis && mdata.axis != 0
        mod_shape_sum = sum(size(mod, axis) for mod ∈ values(mdata.mod))
    else
        mod_shape_sum = length(union(String[], getproperty(adata, namesattr) for adata ∈ values(mdata.mod)))
    end
    if mod_shape_sum != size(mdata, axis)
        _update_attr!(mdata, attr, axis)
    end
    if length(names) != size(mdata, axis)
        throw(
            ArgumentError(
                "The length of the provided $namesattr ($(length(names))) does not match the length of the MuData object ($(size(mdata, axis))).",
            ),
        )
    end

    setfield!(mdata, namesattr, Index(names))
    attrmap = getproperty(mdata, Symbol(string(attr) * "map"))
    for (modname, mod) ∈ mdata.mod
        newnames = Vector{eltype(names)}(undef, size(mod, axis))
        modmap = vec(attrmap[modname])
        mask = modmap .> 0
        newnames[modmap[mask]] = names[mask]
        setproperty!(mod, namesattr, newnames)
    end
    _update_attr!(mdata, attr, axis)
    return mdata
end

function Base.setproperty!(mdata::MuData, s::Symbol, f)
    if s === :obs_names
        return _set_names!(mdata, :obs, 0x1, f)
    elseif s === :var_names
        return _set_names!(mdata, :var, 0x2, f)
    else
        return setfield!(mdata, s, convert(fieldtype(MuData, s), f))
    end
end
