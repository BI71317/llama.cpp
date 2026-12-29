# Writes a header with one hash over the inputs that decide the SPIR-V of a shader recipe, for the pipeline cache key.
#
# Usage: cmake -DSOURCES=<embedded sources cpp> -DWRAPPER=<ggml-vulkan-shaderc.cpp> -DSHADERC=<shaderc library> -DOUTPUT=<header> -P shader-digest.cmake

set(hashes "")
foreach(file IN ITEMS "${SOURCES}" "${WRAPPER}" "${SHADERC}")
    file(SHA256 "${file}" hash)
    string(APPEND hashes "${hash}\n")
endforeach()
string(SHA256 digest "${hashes}")

# Rewrite only on change, so the build does not recompile the users of the header.
file(CONFIGURE OUTPUT "${OUTPUT}" CONTENT "#pragma once\n#define GGML_VK_SHADER_DIGEST \"${digest}\"\n" @ONLY)
