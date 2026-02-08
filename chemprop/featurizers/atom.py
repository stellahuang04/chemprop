from enum import auto
from typing import Sequence

import numpy as np
from rdkit.Chem.rdchem import Atom, HybridizationType, ChiralType

from chemprop.featurizers.base import VectorFeaturizer
from chemprop.utils.utils import EnumMapping

print("### LOADED atom.py ###", __file__)

class MultiHotAtomFeaturizer(VectorFeaturizer[Atom]):
    """A :class:`MultiHotAtomFeaturizer` uses a multi-hot encoding to featurize atoms.

    .. seealso::
        The class provides three default parameterization schemes:

        * :meth:`MultiHotAtomFeaturizer.v1`
        * :meth:`MultiHotAtomFeaturizer.v2`
        * :meth:`MultiHotAtomFeaturizer.organic`

    The generated atom features are ordered as follows:
    * atomic number
    * degree
    * formal charge
    * chiral tag
    * number of hydrogens
    * hybridization
    * aromaticity
    * mass

    .. important::
        Each feature, except for aromaticity and mass, includes a pad for unknown values.

    Parameters
    ----------
    atomic_nums : Sequence[int]
        the choices for atom type denoted by atomic number. Ex: ``[4, 5, 6]`` for C, N and O.
    degrees : Sequence[int]
        the choices for number of bonds an atom is engaged in.
    formal_charges : Sequence[int]
        the choices for integer electronic charge assigned to an atom.
    chiral_tags : Sequence[int]
        the choices for an atom's chiral tag. See :class:`rdkit.Chem.rdchem.ChiralType` for possible integer values.
    num_Hs : Sequence[int]
        the choices for number of bonded hydrogen atoms.
    hybridizations : Sequence[int]
        the choices for an atom’s hybridization type. See :class:`rdkit.Chem.rdchem.HybridizationType` for possible integer values.
    """

    def __init__(
        self,
        atomic_nums: Sequence[int],
        degrees: Sequence[int],
        formal_charges: Sequence[int],
        chiral_tags: Sequence[int],
        num_Hs: Sequence[int],
        hybridizations: Sequence[int],
    ):
        self.atomic_nums = {j: i for i, j in enumerate(atomic_nums)}
        self.degrees = {i: i for i in degrees}
        self.formal_charges = {j: i for i, j in enumerate(formal_charges)}
        self.chiral_tags = {i: i for i in chiral_tags}
        self.num_Hs = {i: i for i in num_Hs}
        self.hybridizations = {ht: i for i, ht in enumerate(hybridizations)}

        self._subfeats: list[dict] = [
            self.atomic_nums,
            self.degrees,
            self.formal_charges,
            self.chiral_tags,
            self.num_Hs,
            self.hybridizations,
        ]
        subfeat_sizes = [
            1 + len(self.atomic_nums),
            1 + len(self.degrees),
            1 + len(self.formal_charges),
            1 + len(self.chiral_tags),
            1 + len(self.num_Hs),
            1 + len(self.hybridizations),
            1,
            1,
        ]
        self.__size = sum(subfeat_sizes)

    def __len__(self) -> int:
        return self.__size

    def __call__(self, a: Atom | None) -> np.ndarray:
        x = np.zeros(self.__size)

        if a is None:
            return x

        feats = [
            a.GetAtomicNum(),
            a.GetTotalDegree(),
            a.GetFormalCharge(),
            int(a.GetChiralTag()),
            int(a.GetTotalNumHs()),
            a.GetHybridization(),
        ]
        i = 0
        for feat, choices in zip(feats, self._subfeats):
            j = choices.get(feat, len(choices))
            x[i + j] = 1
            i += len(choices) + 1
        x[i] = int(a.GetIsAromatic())
        x[i + 1] = 0.01 * a.GetMass()

        return x

    def num_only(self, a: Atom) -> np.ndarray:
        """featurize the atom by setting only the atomic number bit"""
        x = np.zeros(len(self))

        if a is None:
            return x

        i = self.atomic_nums.get(a.GetAtomicNum(), len(self.atomic_nums))
        x[i] = 1

        return x

    @classmethod
    def v1(cls, max_atomic_num: int = 100):
        """The original implementation used in Chemprop V1 [1]_, [2]_.

        Parameters
        ----------
        max_atomic_num : int, default=100
            Include a bit for all atomic numbers in the interval :math:`[1, \mathtt{max\_atomic\_num}]`

        References
        -----------
        .. [1] Yang, K.; Swanson, K.; Jin, W.; Coley, C.; Eiden, P.; Gao, H.; Guzman-Perez, A.; Hopper, T.;
            Kelley, B.; Mathea, M.; Palmer, A. "Analyzing Learned Molecular Representations for Property Prediction."
            J. Chem. Inf. Model. 2019, 59 (8), 3370–3388. https://doi.org/10.1021/acs.jcim.9b00237
        .. [2] Heid, E.; Greenman, K.P.; Chung, Y.; Li, S.C.; Graff, D.E.; Vermeire, F.H.; Wu, H.; Green, W.H.; McGill,
            C.J. "Chemprop: A machine learning package for chemical property prediction." J. Chem. Inf. Model. 2024,
            64 (1), 9–17. https://doi.org/10.1021/acs.jcim.3c01250
        """

        return cls(
            atomic_nums=list(range(1, max_atomic_num + 1)),
            degrees=list(range(6)),
            formal_charges=[-1, -2, 1, 2, 0],
            chiral_tags=list(range(4)),
            num_Hs=list(range(5)),
            hybridizations=[
                HybridizationType.SP,
                HybridizationType.SP2,
                HybridizationType.SP3,
                HybridizationType.SP3D,
                HybridizationType.SP3D2,
            ],
        )

    @classmethod
    def v2(cls):
        """An implementation that includes an atom type bit for all elements in the first four rows of the periodic table plus iodine."""

        return cls(
            atomic_nums=list(range(1, 37)) + [53],
            degrees=list(range(6)),
            formal_charges=[-1, -2, 1, 2, 0],
            chiral_tags=list(range(4)),
            num_Hs=list(range(5)),
            hybridizations=[
                HybridizationType.S,
                HybridizationType.SP,
                HybridizationType.SP2,
                HybridizationType.SP2D,
                HybridizationType.SP3,
                HybridizationType.SP3D,
                HybridizationType.SP3D2,
            ],
        )

    @classmethod
    def organic(cls):
        r"""A specific parameterization intended for use with organic or drug-like molecules.

        This parameterization features:
            1. includes an atomic number bit only for H, B, C, N, O, F, Si, P, S, Cl, Br, and I atoms
            2. a hybridization bit for :math:`s, sp, sp^2` and :math:`sp^3` hybridizations.
        """

        return cls(
            atomic_nums=[1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53],
            degrees=list(range(6)),
            formal_charges=[-1, -2, 1, 2, 0],
            chiral_tags=list(range(4)),
            num_Hs=list(range(5)),
            hybridizations=[
                HybridizationType.S,
                HybridizationType.SP,
                HybridizationType.SP2,
                HybridizationType.SP3,
            ],
        )


class RIGRAtomFeaturizer(VectorFeaturizer[Atom]):
    """A :class:`RIGRAtomFeaturizer` uses a multi-hot encoding to featurize atoms using
    resonance-invariant features [1]_.

    The generated atom features are ordered as follows:
    * atomic number
    * degree
    * number of hydrogens
    * mass

    References
    -----------
    .. [1] Zalte, A. S.; Pang, H.-W.; Doner, A. C.; Green, W. H.
        "RIGR: Resonance-Invariant Graph Representation for Molecular Property Prediction."
        J. Chem. Inf. Model. 2025, 65 (20), 10832–10843. https://doi.org/10.1021/acs.jcim.5c00495
    """

    def __init__(
        self,
        atomic_nums: Sequence[int] | None = None,
        degrees: Sequence[int] | None = None,
        num_Hs: Sequence[int] | None = None,
    ):
        self.atomic_nums = {j: i for i, j in enumerate(atomic_nums or list(range(1, 37)) + [53])}
        self.degrees = {i: i for i in (degrees or list(range(6)))}
        self.num_Hs = {i: i for i in (num_Hs or list(range(5)))}

        self._subfeats: list[dict] = [self.atomic_nums, self.degrees, self.num_Hs]
        subfeat_sizes = [1 + len(self.atomic_nums), 1 + len(self.degrees), 1 + len(self.num_Hs), 1]
        self.__size = sum(subfeat_sizes)

    def __len__(self) -> int:
        return self.__size

    def __call__(self, a: Atom | None) -> np.ndarray:
        x = np.zeros(self.__size)

        if a is None:
            return x

        feats = [a.GetAtomicNum(), a.GetTotalDegree(), int(a.GetTotalNumHs())]
        i = 0
        for feat, choices in zip(feats, self._subfeats):
            j = choices.get(feat, len(choices))
            x[i + j] = 1
            i += len(choices) + 1
        x[i] = 0.01 * a.GetMass()  # scaled to about the same range as other features

        return x

    def num_only(self, a: Atom) -> np.ndarray:
        """featurize the atom by setting only the atomic number bit"""
        x = np.zeros(len(self))

        if a is None:
            return x

        i = self.atomic_nums.get(a.GetAtomicNum(), len(self.atomic_nums))
        x[i] = 1

        return x


class AtomFeatureMode(EnumMapping):
    """The mode of an atom is used for featurization into a `MolGraph`"""

    V1 = auto()
    V2 = auto()
    ORGANIC = auto()
    RIGR = auto()


def get_multi_hot_atom_featurizer(mode: str | AtomFeatureMode) -> MultiHotAtomFeaturizer:
    """Build the corresponding multi-hot atom featurizer."""
    match AtomFeatureMode.get(mode):
        case AtomFeatureMode.V1:
            return MultiHotAtomFeaturizer.v1()
        case AtomFeatureMode.V2:
            return MultiHotAtomFeaturizer.v2()
        case AtomFeatureMode.ORGANIC:
            return MultiHotAtomFeaturizer.organic()
        case AtomFeatureMode.RIGR:
            return RIGRAtomFeaturizer()
        case _:
            raise RuntimeError("unreachable code reached!")

# -----------------------------
# New: SwitchAtomFeaturizer (old + overlap + new, all with per-feature toggles)
# -----------------------------

DEFAULT_ATOMIC_NUMS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]  # organic-like
DEFAULT_HYBRIDIZATIONS = [
    HybridizationType.S,
    HybridizationType.SP,
    HybridizationType.SP2,
    HybridizationType.SP3,
    HybridizationType.SP3D,
    HybridizationType.SP3D2,
]
# tetrahedral-focused chiral tags
DEFAULT_CHIRAL_TAGS = [
    int(ChiralType.CHI_UNSPECIFIED),
    int(ChiralType.CHI_TETRAHEDRAL_CW),
    int(ChiralType.CHI_TETRAHEDRAL_CCW),
]

# For a stable heuristic of "degree of unsaturation" on an atom
TYPICAL_VALENCE = {
    1: 1,   # H
    5: 3,   # B
    6: 4,   # C
    7: 3,   # N
    8: 2,   # O
    9: 1,   # F
    14: 4,  # Si
    15: 3,  # P
    16: 2,  # S
    17: 1,  # Cl
    35: 1,  # Br
    53: 1,  # I
}


class SwitchAtomFeaturizer(VectorFeaturizer[Atom]):
    """
    A switchable atom featurizer that includes Chemprop's original MultiHotAtomFeaturizer features
    (now individually toggleable) + your newly added features.

    Output order = (enabled features are concatenated in this exact order)

    -------------------------
    [OLD-only (in Chemprop MultiHotAtomFeaturizer, NOT in your new list)]
    -------------------------
    * degree
    * mass

    -------------------------
    [OVERLAP (in both Chemprop MultiHotAtomFeaturizer AND your new list)]
    -------------------------
    * atomic number
    * formal charge
    * chiral tag
    * number of hydrogens
    * hybridization
    * aromaticity

    -------------------------
    [NEW-only (in your new list, NOT in Chemprop MultiHotAtomFeaturizer)]
    -------------------------
    * degree of unsaturation
    * total valence
    * within a ring
    """

    def __init__(
        self,

        # ---- OLD-only toggles ----
        use_degree: bool = False,
        use_mass: bool = False,

        # ---- OVERLAP toggles ----
        use_atomic_number: bool = False,         # (= element)
        use_formal_charge: bool = False,
        use_chiral_tag: bool = False,            # (= tetrahedral chirality)
        use_num_H: bool = False,
        use_hybridization: bool = False,
        use_aromaticity: bool = False,

        # ---- NEW-only toggles ----
        use_degree_unsaturation: bool = False,
        use_total_valence: bool = False,
        use_in_ring: bool = False,

        # vocab/config for one-hot features
        atomic_nums: Sequence[int] = DEFAULT_ATOMIC_NUMS,
        degrees: Sequence[int] = tuple(range(6)),
        formal_charges: Sequence[int] = (-1, -2, 1, 2, 0),
        chiral_tags: Sequence[int] = DEFAULT_CHIRAL_TAGS,
        num_Hs: Sequence[int] = tuple(range(5)),
        hybridizations: Sequence[HybridizationType] = DEFAULT_HYBRIDIZATIONS,
    ):
        # toggles
        self.use_degree = use_degree
        self.use_mass = use_mass

        self.use_atomic_number = use_atomic_number
        self.use_formal_charge = use_formal_charge
        self.use_chiral_tag = use_chiral_tag
        self.use_num_H = use_num_H
        self.use_hybridization = use_hybridization
        self.use_aromaticity = use_aromaticity

        self.use_degree_unsaturation = use_degree_unsaturation
        self.use_total_valence = use_total_valence
        self.use_in_ring = use_in_ring

        # one-hot maps (+ unknown pad at end)
        self.atomic_nums = {z: i for i, z in enumerate(atomic_nums)}
        self.degrees = {d: i for i, d in enumerate(degrees)}
        self.formal_charges = {c: i for i, c in enumerate(formal_charges)}
        self.chiral_tags = {t: i for i, t in enumerate(chiral_tags)}
        self.num_Hs = {h: i for i, h in enumerate(num_Hs)}
        self.hybridizations = {hyb: i for i, hyb in enumerate(hybridizations)}

    def __len__(self) -> int:
        dim = 0

        # OLD-only
        if self.use_degree:
            dim += 1 + len(self.degrees)
        if self.use_mass:
            dim += 1

        # OVERLAP
        if self.use_atomic_number:
            dim += 1 + len(self.atomic_nums)
        if self.use_formal_charge:
            dim += 1 + len(self.formal_charges)
        if self.use_chiral_tag:
            dim += 1 + len(self.chiral_tags)
        if self.use_num_H:
            dim += 1 + len(self.num_Hs)
        if self.use_hybridization:
            dim += 1 + len(self.hybridizations)
        if self.use_aromaticity:
            dim += 1

        # NEW-only
        if self.use_degree_unsaturation:
            dim += 1
        if self.use_total_valence:
            dim += 1
        if self.use_in_ring:
            dim += 1

        return dim

    def __call__(self, a: Atom | None) -> np.ndarray:
        x = np.zeros(len(self), dtype=np.float32)
        if a is None:
            return x

        i = 0

        # -------------------------
        # OLD-only
        # -------------------------
        if self.use_degree:
            deg = int(a.GetTotalDegree())
            j = self.degrees.get(deg, len(self.degrees))
            x[i + j] = 1.0
            i += 1 + len(self.degrees)

        if self.use_mass:
            x[i] = float(0.01 * a.GetMass())
            i += 1

        # -------------------------
        # OVERLAP
        # -------------------------
        if self.use_atomic_number:
            j = self.atomic_nums.get(a.GetAtomicNum(), len(self.atomic_nums))
            x[i + j] = 1.0
            i += 1 + len(self.atomic_nums)

        if self.use_formal_charge:
            chg = int(a.GetFormalCharge())
            j = self.formal_charges.get(chg, len(self.formal_charges))
            x[i + j] = 1.0
            i += 1 + len(self.formal_charges)

        if self.use_chiral_tag:
            tag = int(a.GetChiralTag())
            j = self.chiral_tags.get(tag, len(self.chiral_tags))
            x[i + j] = 1.0
            i += 1 + len(self.chiral_tags)

        if self.use_num_H:
            h = int(a.GetTotalNumHs())
            j = self.num_Hs.get(h, len(self.num_Hs))
            x[i + j] = 1.0
            i += 1 + len(self.num_Hs)

        if self.use_hybridization:
            hyb = a.GetHybridization()
            j = self.hybridizations.get(hyb, len(self.hybridizations))
            x[i + j] = 1.0
            i += 1 + len(self.hybridizations)

        if self.use_aromaticity:
            x[i] = 1.0 if a.GetIsAromatic() else 0.0
            i += 1

        # -------------------------
        # NEW-only
        # -------------------------
        if self.use_degree_unsaturation:
            z = a.GetAtomicNum()
            tv = float(TYPICAL_VALENCE.get(z, a.GetTotalValence()))

            bond_order_sum = 0.0
            mol = a.GetOwningMol()
            ai = a.GetIdx()
            for nbr in a.GetNeighbors():
                b = mol.GetBondBetweenAtoms(ai, nbr.GetIdx())
                bond_order_sum += b.GetBondTypeAsDouble()

            num_h = float(a.GetTotalNumHs())
            unsat = tv - bond_order_sum - num_h
            if unsat < 0:
                unsat = 0.0

            x[i] = float(unsat)
            i += 1

        if self.use_total_valence:
            x[i] = float(a.GetTotalValence())
            i += 1

        if self.use_in_ring:
            x[i] = 1.0 if a.IsInRing() else 0.0
            i += 1

        return x
