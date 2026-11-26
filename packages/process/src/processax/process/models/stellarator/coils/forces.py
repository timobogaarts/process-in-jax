"""Stellarator TF coil force density, stress and centering force, from scaling relations."""


def calculate_max_force_density(
    a_tf_wp_no_insulation,
    max_force_density_ref,
    f_st_i_total,
    f_st_n_coils,
    b_tf_inboard_peak_symmetric,
    wp_bmax,
    wp_area,
):
    """Maximum force density (MN/m^3) in the TF coil winding pack, from scaling."""
    return (
        max_force_density_ref
        * f_st_i_total
        / f_st_n_coils
        * b_tf_inboard_peak_symmetric
        / wp_bmax
        * wp_area
        / a_tf_wp_no_insulation
    )


def calculate_max_force_density_mnm(
    max_force_density_mnm,
    f_st_i_total,
    f_st_n_coils,
    b_tf_inboard_peak_symmetric,
    wp_bmax,
):
    """Maximum force per unit length (MN/m) in the TF coil winding pack, from scaling."""
    return (
        max_force_density_mnm
        * f_st_i_total
        / f_st_n_coils
        * b_tf_inboard_peak_symmetric
        / wp_bmax
    )


def calculate_maximum_stress(max_force_density, dr_tf_wp_with_insulation):
    """Approximate maximum stress (Pa) in the TF coil, used by the TF stress constraint."""
    return max_force_density * dr_tf_wp_with_insulation * 1.0e6


def calculate_max_lateral_force_density(
    a_tf_wp_no_insulation,
    max_lateral_force_density,
    f_st_i_total,
    f_st_n_coils,
    b_tf_inboard_peak_symmetric,
    wp_bmax,
    wp_area,
):
    """Maximum lateral force density (MN/m^3) in the TF coil winding pack, from scaling."""
    return (
        max_lateral_force_density
        * f_st_i_total
        / f_st_n_coils
        * b_tf_inboard_peak_symmetric
        / wp_bmax
        * wp_area
        / a_tf_wp_no_insulation
    )


def calculate_max_radial_force_density(
    a_tf_wp_no_insulation,
    max_radial_force_density,
    f_st_i_total,
    f_st_n_coils,
    b_tf_inboard_peak_symmetric,
    wp_bmax,
    wp_area,
):
    """Maximum radial force density (MN/m^3) in the TF coil winding pack, from scaling."""
    return (
        max_radial_force_density
        * f_st_i_total
        / f_st_n_coils
        * b_tf_inboard_peak_symmetric
        / wp_bmax
        * wp_area
        / a_tf_wp_no_insulation
    )


def calculate_centering_force_max_mn(
    centering_force_max_mn,
    f_st_i_total,
    f_st_n_coils,
    b_tf_inboard_peak_symmetric,
    wp_bmax,
    coillength,
    n_tf_coils,
    len_tf_coil,
):
    """Maximum centering force (MN) in the TF coils, from scaling."""
    return (
        centering_force_max_mn
        * f_st_i_total
        / f_st_n_coils
        * b_tf_inboard_peak_symmetric
        / wp_bmax
        * coillength
        / n_tf_coils
        / len_tf_coil
    )


def calculate_centering_force_min_mn(
    centering_force_min_mn,
    f_st_i_total,
    f_st_n_coils,
    b_tf_inboard_peak_symmetric,
    wp_bmax,
    coillength,
    n_tf_coils,
    len_tf_coil,
):
    """Minimum centering force (MN) in the TF coils, from scaling."""
    return (
        centering_force_min_mn
        * f_st_i_total
        / f_st_n_coils
        * b_tf_inboard_peak_symmetric
        / wp_bmax
        * coillength
        / n_tf_coils
        / len_tf_coil
    )


def calculate_centering_force_avg_mn(
    centering_force_avg_mn,
    f_st_i_total,
    f_st_n_coils,
    b_tf_inboard_peak_symmetric,
    wp_bmax,
    coillength,
    n_tf_coils,
    len_tf_coil,
):
    """Average centering force (MN) in the TF coils, from scaling."""
    return (
        centering_force_avg_mn
        * f_st_i_total
        / f_st_n_coils
        * b_tf_inboard_peak_symmetric
        / wp_bmax
        * coillength
        / n_tf_coils
        / len_tf_coil
    )
