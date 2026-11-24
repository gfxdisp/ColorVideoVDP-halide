# Turns data/display_models.json and data/color_spaces.json (both copied from
# the official ColorVideoVDP) into a C++ header defining
#   inline constexpr cvvdp::DisplayModel kDisplayModels[] = { ... };
# (DisplayModel is declared in src/lib/display_model.h.) Runs at configure time,
# and CMake re-runs it whenever either JSON file changes.
#
# Missing keys get the official defaults (pycvvdp/display_model.py):
# colorspace "sRGB", contrast max_luminance/min_luminance or else 500,
# E_ambient 0, k_refl 0.005, viewing distance 3 m for displays given by
# fov_diagonal. diagonal_inches and fov_diagonal are 0 when not given.

# Reads `key` of `object_json` into `out_var`, or `default` if it's missing.
function(_cvvdp_json_or_default out_var object_json key default)
  string(JSON value ERROR_VARIABLE missing GET "${object_json}" ${key})
  if (missing)
    set(value "${default}")
  endif ()
  set(${out_var} "${value}" PARENT_SCOPE)
endfunction()

function(cvvdp_generate_displays displays_file colorspaces_file out_header)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               "${displays_file}" "${colorspaces_file}")
  file(READ "${displays_file}" displays)
  file(READ "${colorspaces_file}" colorspaces)

  set(body "")
  string(JSON count LENGTH "${displays}")
  math(EXPR last "${count} - 1")
  foreach (i RANGE ${last})
    string(JSON name MEMBER "${displays}" ${i})
    string(JSON model GET "${displays}" "${name}")

    # Keys the official supports but no official display uses; refuse them
    # rather than silently ignoring them.
    foreach (unsupported IN ITEMS exposure EOTF pixels_per_degree)
      string(JSON ignored ERROR_VARIABLE missing GET "${model}" ${unsupported})
      if (NOT missing)
        message(FATAL_ERROR "${displays_file}: display '${name}' sets '${unsupported}', "
                            "which is not supported yet")
      endif ()
    endforeach ()

    string(JSON y_peak GET "${model}" max_luminance)
    # Contrast: from min_luminance if given (as the official computes it),
    # else the contrast key, else 500.
    string(JSON min_luminance ERROR_VARIABLE missing GET "${model}" min_luminance)
    if (missing)
      _cvvdp_json_or_default(contrast "${model}" contrast 500)
    else ()
      set(contrast "double(${y_peak}) / ${min_luminance}")
    endif ()
    _cvvdp_json_or_default(e_ambient "${model}" E_ambient 0)
    _cvvdp_json_or_default(k_refl "${model}" k_refl 0.005)
    _cvvdp_json_or_default(colorspace "${model}" colorspace "sRGB")

    # The colour space gives the EOTF and the RGB -> XYZ matrix.
    string(JSON space ERROR_VARIABLE missing GET "${colorspaces}" "${colorspace}")
    if (missing)
      message(FATAL_ERROR "${displays_file}: display '${name}' uses colour space "
                          "'${colorspace}', which is not in ${colorspaces_file}")
    endif ()
    string(JSON eotf GET "${space}" EOTF)
    set(gamma 0)
    if (eotf STREQUAL "sRGB")
      set(eotf Eotf::Srgb)
    elseif (eotf STREQUAL "PQ")
      set(eotf Eotf::Pq)
    elseif (eotf STREQUAL "HLG")
      set(eotf Eotf::Hlg)
    elseif (eotf STREQUAL "linear")
      set(eotf Eotf::Linear)
    elseif (eotf MATCHES "^[0-9]")  # a number such as "2.2" is a gamma
      set(gamma "${eotf}")
      set(eotf Eotf::Gamma)
    else ()
      message(FATAL_ERROR "${colorspaces_file}: unknown EOTF '${eotf}' in '${colorspace}'")
    endif ()

    set(rows "")
    foreach (row IN ITEMS RGB2X RGB2Y RGB2Z)
      string(JSON row_json ERROR_VARIABLE missing GET "${space}" ${row})
      if (missing)
        message(FATAL_ERROR "${colorspaces_file}: colour space '${colorspace}' (used by "
                            "display '${name}') has no ${row} row")
      endif ()
      set(values "")
      foreach (j RANGE 2)
        string(JSON value GET "${space}" ${row} ${j})
        list(APPEND values "${value}")
      endforeach ()
      list(JOIN values ", " values)
      list(APPEND rows "{${values}}")
    endforeach ()
    list(JOIN rows ", " rows)

    # Geometry, read as the official display_model.py does. Lengths in inches
    # are converted to metres in the generated C++ (CMake has no float maths).
    string(JSON width GET "${model}" resolution 0)
    string(JSON height GET "${model}" resolution 1)
    _cvvdp_json_or_default(fov_diagonal "${model}" fov_diagonal 0)
    string(JSON distance ERROR_VARIABLE missing GET "${model}" viewing_distance_meters)
    if (missing)
      string(JSON distance ERROR_VARIABLE missing GET "${model}" viewing_distance_inches)
      if (NOT missing)
        set(distance "${distance} * 0.0254")
      elseif (NOT fov_diagonal STREQUAL "0")
        set(distance 3)  # the official default for headsets given by field of view
      else ()
        message(FATAL_ERROR "${displays_file}: display '${name}' has no viewing distance")
      endif ()
    endif ()
    string(JSON diagonal ERROR_VARIABLE missing GET "${model}" diagonal_size_inches)
    if (missing)
      string(JSON diagonal ERROR_VARIABLE missing GET "${model}" diagonal_size_meters)
      if (NOT missing)
        set(diagonal "${diagonal} / 0.0254")
      elseif (fov_diagonal STREQUAL "0")
        message(FATAL_ERROR "${displays_file}: display '${name}' needs diagonal_size_inches "
                            "or fov_diagonal")
      else ()
        set(diagonal 0)
      endif ()
    endif ()

    string(APPEND body "    {\n"
                       "        /* name */ \"${name}\",\n"
                       "        /* y_peak */ ${y_peak},\n"
                       "        /* contrast */ ${contrast},\n"
                       "        /* e_ambient */ ${e_ambient},\n"
                       "        /* k_refl */ ${k_refl},\n"
                       "        /* eotf (${colorspace}) */ ${eotf},\n"
                       "        /* gamma */ ${gamma},\n"
                       "        /* rgb2xyz */ {${rows}},\n"
                       "        /* resolution */ {${width}, ${height}},\n"
                       "        /* distance_m */ ${distance},\n"
                       "        /* diagonal_inches */ ${diagonal},\n"
                       "        /* fov_diagonal */ ${fov_diagonal},\n"
                       "    },\n")
  endforeach ()

  set(header "// Generated by cmake/generate_displays.cmake from data/display_models.json
// and data/color_spaces.json. Do not edit: change the JSON files instead.
#pragma once

#include \"display_model.h\"

namespace cvvdp {

inline constexpr DisplayModel kDisplayModels[] = {
${body}};

}  // namespace cvvdp
")
  file(WRITE "${out_header}.tmp" "${header}")
  configure_file("${out_header}.tmp" "${out_header}" COPYONLY)
endfunction()
