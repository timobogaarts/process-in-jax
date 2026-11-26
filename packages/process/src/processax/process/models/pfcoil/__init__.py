"""Pure functions of PROCESS's PFCoil and CSCoil, split into geometry, currents, fields and masses.

A machine states its coil layout as a `PFCoilTopology`, the value of the graph input `.pf_coil.topology`. Every PF node
that needs a coil count, an index or a location reads it from there. REFERENCE_TOPOLOGY and SPHERICAL_TOKAMAK_TOPOLOGY
are the two layouts the reference machines use.
"""

import dataclasses
import enum

class PFLocation(enum.IntEnum):
    """Location of a PF coil group: the four placement rules of PROCESS."""

    ABOVE_CS         = 1
    ABOVE_TF         = 2
    OUTSIDE_TF       = 3
    GENERALLY_PLACED = 4


@dataclasses.dataclass(frozen=True)
class PFCoilGroup:
    """One group of PF coils: a set of coils that PROCESS places by one rule and drives with one current."""

    n_coils: int
    """Coils in the group: 1 for a single coil, 2 for a symmetric up-down pair."""

    location: PFLocation
    """Where the group sits: it selects the placement rule and whether the group's current is fixed analytically
    (above the TF) or solved for (outside the TF)."""


@dataclasses.dataclass(frozen=True)
class PFCoilTopology:
    """The PF coil layout of a machine: the coil groups, in order, and whether there is a central solenoid (CS).

    A machine states it once, as the value of `.pf_coil.topology`. It is made of plain integers, enums and tuples, so
    it is hashable and stays a concrete Python value when the graph is traced: nodes use it to size arrays and to loop
    over coils. Everything else (group count, coil counts, indices, the per-group tuples) is derived from `groups`, so
    nothing here can disagree with anything else.

    Two instances exist: REFERENCE_TOPOLOGY (conventional tokamak) and SPHERICAL_TOKAMAK_TOPOLOGY.

    The per-coil arrays of the graph (currents, turns, positions, ...) hold the PF coils in group-then-coil order,
    then the CS if there is one (`n_cs_pf_coils` entries); the arrays with a plasma row hold one more row, the plasma.
    """

    groups: tuple[PFCoilGroup, ...]
    """The PF coil groups, in the order of the per-coil arrays."""

    has_central_solenoid: bool
    """Whether there is a central solenoid. False means absent, not zero: the CS has no slot in any per-coil array."""

    n_cs_current_filaments: int = 7
    """Number of current filaments per half of the CS (default 7), used to model the solenoid's field; ignored when
    there is no central solenoid."""

    @property
    def n_pf_coil_groups(self) -> int:
        """Number of PF coil groups."""
        return len(self.groups)

    @property
    def n_pf_coils_in_group(self) -> tuple[int, ...]:
        """Number of coils in each group, one entry per group."""
        return tuple(group.n_coils for group in self.groups)

    @property
    def i_pf_location(self) -> tuple[PFLocation, ...]:
        """Where each group sits, one `PFLocation` per group."""
        return tuple(group.location for group in self.groups)

    @property
    def n_pf_coils(self) -> int:
        """PF coils, flattened over groups in group-then-coil order."""
        return sum(self.n_pf_coils_in_group)

    @property
    def cs_index(self) -> int:
        """The CS's slot in every per-coil array.

        Raises
        ------
        AttributeError
            When there is no central solenoid.
        """
        if not self.has_central_solenoid:
            raise AttributeError(
                "this machine has no central solenoid, so there is no "
                "cs_index -- see PFCoilTopology.has_central_solenoid"
            )
        return self.n_pf_coils

    @property
    def n_cs_pf_coils(self) -> int:
        """The PF coils plus the CS if there is one."""
        return self.n_pf_coils + (1 if self.has_central_solenoid else 0)

    @property
    def plasma_index(self) -> int:
        """The plasma's slot: one past the last coil, in the arrays that carry a plasma row."""
        return self.n_cs_pf_coils

    @property
    def nfxf(self) -> int:
        """The number of CS current filaments (0 when there is no CS)."""
        return 2 * self.n_cs_current_filaments if self.has_central_solenoid else 0

    def coils_of_group(self, group: int) -> range:
        """The flattened coil indices belonging to one group."""
        start = sum(self.n_pf_coils_in_group[:group])
        return range(start, start + self.n_pf_coils_in_group[group])

    def first_coil_of_group(self, group: int) -> int:
        """The flattened index of a group's first coil."""
        return sum(self.n_pf_coils_in_group[:group])

    def last_coil_of_group(self, group: int) -> int:
        """The flattened index of a group's last coil."""
        return sum(self.n_pf_coils_in_group[: group + 1]) - 1

    def group_of_coil(self, coil: int) -> int:
        """Which group a flattened coil index belongs to.

        Raises
        ------
        IndexError
            If `coil` is not one of this topology's PF coils.
        """
        seen = 0
        for group, n in enumerate(self.n_pf_coils_in_group):
            seen += n
            if coil < seen:
                return group
        raise IndexError(coil)

    def groups_at(self, *locations: PFLocation) -> tuple[int, ...]:
        """The group indices whose `i_pf_location` is one of `locations`, in order."""
        return tuple(
            group
            for group, location in enumerate(self.i_pf_location)
            if location in locations
        )


def require_central_solenoid(topology, present, variant):
    """Check, while the graph is traced, that a variant written for one arm runs on a layout of that arm.

    The slot picks the arm (with or without a central solenoid); the layout sizes the arrays. This keeps the two from
    disagreeing silently: a variant never branches on the layout, it only refuses one that is not its own.
    """
    if topology.has_central_solenoid != present:
        arm = "with" if present else "without"
        raise ValueError(f"{variant} is the variant {arm} a central solenoid, but the PF coil layout says "
                         f"has_central_solenoid={topology.has_central_solenoid}")


REFERENCE_TOPOLOGY = PFCoilTopology(
    groups=(
        PFCoilGroup(1, PFLocation.ABOVE_TF),
        PFCoilGroup(1, PFLocation.ABOVE_TF),
        PFCoilGroup(2, PFLocation.OUTSIDE_TF),
        PFCoilGroup(2, PFLocation.OUTSIDE_TF),
    ),
    has_central_solenoid=True,
)
"""Reference topology: six PF coils at 0-5, the CS at 6, the plasma at 7, 14 CS filaments.

Groups 0 and 1 hold one coil each, above the TF; groups 2 and 3 hold a symmetric pair each, outside the TF.
"""

SPHERICAL_TOKAMAK_TOPOLOGY = PFCoilTopology(
    groups=(
        PFCoilGroup(2, PFLocation.ABOVE_TF),
        PFCoilGroup(2, PFLocation.OUTSIDE_TF),
        PFCoilGroup(2, PFLocation.OUTSIDE_TF),
        PFCoilGroup(2, PFLocation.GENERALLY_PLACED),
    ),
    has_central_solenoid=False,
)
"""Spherical tokamak topology: eight PF coils and no CS, so the plasma sits at index 8.

Group 0 is a top and bottom pair above the TF; groups 1 and 2 are symmetric pairs outside the TF;
group 3 is placed from rref and zref about the plasma centre.
"""

NPTS = 32
"""Number of midplane test points for the plasma-initiation null-field solve (a literal, bounded by 32)."""
