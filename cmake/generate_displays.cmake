# Turns data/display_models.json and data/color_spaces.json (both copied from
# the official ColorVideoVDP) into a C++ header defining
#   inline constexpr cvvdp_display_model kDisplayModels[] = { ... };
#   inline constexpr double kRgb2XyzBt709[3][3], kRgb2XyzBt2020[3][3];
# (cvvdp_display_model is the C API's, in include/cvvdp.h.) Runs at configure
# time, and CMake re-runs it whenever either JSON file changes.
#
# Missing keys get the official defaults (pycvvdp/display_model.py):
# colorspace "sRGB", contrast max_luminance/min_luminance or else 500,
# E_ambient 0, k_refl 0.005, viewing distance 3 m for displays given by
# fov_diagonal. diagonal_size_inches, fov_diagonal and pixels_per_degree are 0
# when not given. A colour space gives the display's EOTF and its primaries,
# which must be BT.709's (as sRGB's) or BT.2020's.

# Reads `key` of `object_json` into `out_var`, or `default` if it's missing.
function(_cvvdp_json_or_default out_var object_json key default)
  string(JSON value ERROR_VARIABLE missing GET "${object_json}" ${key})
  if (missing)
    set(value "${default}")
  endif ()
  set(${out_var} "${value}" PARENT_SCOPE)
endfunction()

# The RGB -> XYZ matrix of colour space `name` (in `colorspaces_json`, read
# from `file`) as C++ rows, "{x0, x1, x2}, {y0, ...}, {z0, ...}", into out_var.
function(_cvvdp_rgb2xyz out_var colorspaces_json name file)
  string(JSON space ERROR_VARIABLE missing GET "${colorspaces_json}" "${name}")
  if (missing)
    message(FATAL_ERROR "${file}: no colour space '${name}'")
  endif ()
  set(rows "")
  foreach (row IN ITEMS RGB2X RGB2Y RGB2Z)
    string(JSON row_json ERROR_VARIABLE missing GET "${space}" ${row})
    if (missing)
      message(FATAL_ERROR "${file}: colour space '${name}' has no ${row} row")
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
  set(${out_var} "${rows}" PARENT_SCOPE)
endfunction()

function(cvvdp_generate_displays displays_file colorspaces_file out_header)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               "${displays_file}" "${colorspaces_file}")
  file(READ "${displays_file}" displays)
  file(READ "${colorspaces_file}" colorspaces)

  # The two sets of primaries (an RGB -> XYZ matrix each) a display can have.
  _cvvdp_rgb2xyz(bt709 "${colorspaces}" "BT.709" "${colorspaces_file}")
  _cvvdp_rgb2xyz(bt2020 "${colorspaces}" "BT.2020-linear" "${colorspaces_file}")

  set(body "")
  string(JSON count LENGTH "${displays}")
  math(EXPR last "${count} - 1")
  foreach (i RANGE ${last})
    string(JSON name MEMBER "${displays}" ${i})
    string(JSON model GET "${displays}" "${name}")

    # Keys the official supports but no official display uses; refuse them
    # rather than silently ignoring them.
    foreach (unsupported IN ITEMS exposure EOTF)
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
      set(eotf CVVDP_EOTF_SRGB)
    elseif (eotf STREQUAL "PQ")
      set(eotf CVVDP_EOTF_PQ)
    elseif (eotf STREQUAL "HLG")
      set(eotf CVVDP_EOTF_HLG)
    elseif (eotf STREQUAL "linear")
      set(eotf CVVDP_EOTF_LINEAR)
    elseif (eotf MATCHES "^[0-9]")  # a number such as "2.2" is a gamma
      set(gamma "${eotf}")
      set(eotf CVVDP_EOTF_GAMMA)
    else ()
      message(FATAL_ERROR "${colorspaces_file}: unknown EOTF '${eotf}' in '${colorspace}'")
    endif ()

    # The primaries: BT.709's or BT.2020's matrix exactly.
    _cvvdp_rgb2xyz(rows "${colorspaces}" "${colorspace}" "${colorspaces_file}")
    if (rows STREQUAL bt709)
      set(primaries CVVDP_BT709)
    elseif (rows STREQUAL bt2020)
      set(primaries CVVDP_BT2020)
    else ()
      message(FATAL_ERROR "${displays_file}: display '${name}' uses colour space "
                          "'${colorspace}', whose primaries are neither BT.709's nor BT.2020's "
                          "(not supported yet)")
    endif ()

    # Geometry, read as the official display_model.py does. Lengths in inches
    # are converted to metres in the generated C++ (CMake has no float maths).
    # A display given by pixels_per_degree needs nothing else but its
    # resolution.
    string(JSON width GET "${model}" resolution 0)
    string(JSON height GET "${model}" resolution 1)
    _cvvdp_json_or_default(fov_diagonal "${model}" fov_diagonal 0)
    _cvvdp_json_or_default(ppd "${model}" pixels_per_degree 0)
    string(JSON distance ERROR_VARIABLE missing GET "${model}" viewing_distance_meters)
    if (missing)
      string(JSON distance ERROR_VARIABLE missing GET "${model}" viewing_distance_inches)
      if (NOT missing)
        set(distance "${distance} * 0.0254")
      elseif (NOT fov_diagonal STREQUAL "0")
        set(distance 3)  # the official default for headsets given by field of view
      elseif (NOT ppd STREQUAL "0")
        set(distance 0)
      else ()
        message(FATAL_ERROR "${displays_file}: display '${name}' has no viewing distance")
      endif ()
    endif ()
    string(JSON diagonal ERROR_VARIABLE missing GET "${model}" diagonal_size_inches)
    if (missing)
      string(JSON diagonal ERROR_VARIABLE missing GET "${model}" diagonal_size_meters)
      if (NOT missing)
        set(diagonal "${diagonal} / 0.0254")
      elseif (fov_diagonal STREQUAL "0" AND ppd STREQUAL "0")
        message(FATAL_ERROR "${displays_file}: display '${name}' needs diagonal_size_inches, "
                            "fov_diagonal or pixels_per_degree")
      else ()
        set(diagonal 0)
      endif ()
    endif ()

    # In cvvdp_display_model's order.
    string(APPEND body "    {\n"
                       "        /* name */ \"${name}\",\n"
                       "        /* max_luminance */ ${y_peak},\n"
                       "        /* contrast */ ${contrast},\n"
                       "        /* E_ambient */ ${e_ambient},\n"
                       "        /* k_refl */ ${k_refl},\n"
                       "        /* EOTF (${colorspace}) */ ${eotf},\n"
                       "        /* gamma */ ${gamma},\n"
                       "        /* colorspace */ ${primaries},\n"
                       "        /* resolution */ {${width}, ${height}},\n"
                       "        /* viewing_distance_meters */ ${distance},\n"
                       "        /* diagonal_size_inches */ ${diagonal},\n"
                       "        /* fov_diagonal */ ${fov_diagonal},\n"
                       "        /* pixels_per_degree */ ${ppd},\n"
                       "    },\n")
  endforeach ()

  set(header "// Generated by cmake/generate_displays.cmake from data/display_models.json
// and data/color_spaces.json. Do not edit: change the JSON files instead.
#pragma once

#include \"cvvdp.h\"

namespace cvvdp {

// RGB -> XYZ for the BT.709 (and sRGB) and BT.2020 primaries.
inline constexpr double kRgb2XyzBt709[3][3] = {${bt709}};
inline constexpr double kRgb2XyzBt2020[3][3] = {${bt2020}};

inline constexpr cvvdp_display_model kDisplayModels[] = {
${body}};

}  // namespace cvvdp
")
  file(WRITE "${out_header}.tmp" "${header}")
  configure_file("${out_header}.tmp" "${out_header}" COPYONLY)
endfunction()
