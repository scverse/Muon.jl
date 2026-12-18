"""Write compatibiliy profiles.

These correspond to the respective [AnnData](https://anndata.scverse.org) versions.

# Members

- `WriteCompat_0_13`
- `WriteCompat_0_14`
"""
@enum WriteCompat begin
    WriteCompat_0_13
    WriteCompat_0_14
end

function Base.convert(::Type{String}, x::WriteCompat)
    if x === WriteCompat_0_13
        return "0.13"
    elseif x == WriteCompat_0_14
        return "0.14"
    end
end
function Base.convert(::Type{WriteCompat}, x::AbstractString)
    if x == "0.13"
        return WriteCompat_0_13
    elseif x == "0.14"
        return WriteCompat_0_14
    else
        throw(DomainError(x))
    end
end

const _Default = @NamedTuple{store_type::Type, type::Type, value::Any}

const _default_options = Dict{Symbol, _Default}(
    :pull_on_update => _Default((store_type=Bool, type=Bool, value=false)),
    :write_compat => _Default((store_type=String, type=WriteCompat, value=WriteCompat_0_13)),
)

"""
    set_options(; kwargs...)

Set package-specific options.

These will be written to `LocalPreferences.toml` in your active project. Supported options are:

- `pull_on_update::Bool` (defaults to `false`): Controls whether to automatically run `pull_obs!`/ `pull_var!` after `update_obs!`/`update_var!`.
- `write_compat::WriteCompat` (defaults to `WriteCompat_0_13`): Controls the on-disk write compatibility profile.

See also [`get_option`](@ref).
"""
function set_options(; kwargs...)
    for (name, value) ∈ kwargs
        if !haskey(_default_options, name)
            throw(ArgumentError("unknown option $name"))
        else
            default = _default_options[name]
            if !isa(value, default.type)
                throw(TypeError(:set_options, "Wrong type for option $name", default.type, typeof(value)))
            end
            @set_preferences!(String(name) => convert(_default_options[name].store_type, value))
        end
    end
end

"""
    get_option(name::String)

Get package-specific options. See [`set_options`](@ref) for the list of available options.
"""
function get_option(name::String)
    try
        default = _default_options[Symbol(name)]
        return convert(default.type, @load_preference(name, default.value))
    catch e
        if isa(e, KeyError)
            throw(ArgumentError("unknown option $name"))
        else
            rethrow()
        end
    end
end
