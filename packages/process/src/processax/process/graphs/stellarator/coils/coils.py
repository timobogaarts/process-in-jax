"""Stellarator coil critical-current nodes."""


from processax.process.graphs.paths import (
    stellarator,
    tfcoil,
)
from processax.process.models.stellarator.coils.coils import (
    intersect_residual,
    jcrit_from_material_bi2212,
    jcrit_from_material_gl_nbti,
    jcrit_from_material_gl_rebco,
    jcrit_from_material_iter_nb3sn,
    jcrit_from_material_iter_nb3sn_user_defined,
    jcrit_from_material_nbti_lubell,
    jcrit_from_material_rebco,
    jcrit_from_material_wst_nb3sn,
)

JcritIterNb3sn = tfcoil.function(jcrit_from_material_iter_nb3sn, "j_crit_sc")


JcritBi2212 = tfcoil.function(jcrit_from_material_bi2212, "j_crit_sc")


JcritNbtiLubell = tfcoil.function(jcrit_from_material_nbti_lubell, "j_crit_sc")


JcritIterNb3snUserDefined = tfcoil.function(
    jcrit_from_material_iter_nb3sn_user_defined, "j_crit_sc"
)


JcritWstNb3sn = tfcoil.function(jcrit_from_material_wst_nb3sn, "j_crit_sc")


JcritRebco = tfcoil.function(jcrit_from_material_rebco, "j_crit_sc")


JcritGlNbti = tfcoil.function(jcrit_from_material_gl_nbti, "j_crit_sc")


JcritGlRebco = tfcoil.function(jcrit_from_material_gl_rebco, "j_crit_sc")


# The `Jcrit*` nodes above: one per superconductor, all writing `j_crit_sc`; no machine places them.


Intersect = stellarator.residual(
    intersect_residual,
    "wp_width_r_min",
    reads={"x": "wp_width_r_min", "x1": "wp_width_r", "y1": "lhs", "x2": "wp_width_r", "y2": "rhs"},
)
