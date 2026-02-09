import logging

from descriptastorus.descriptors import rdDescriptors, rdNormalizedDescriptors
import multiprocess
import numpy as np
from typing import List, Optional, Sequence
from rdkit import Chem
from rdkit.Chem import Descriptors, Mol
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem import AllChem, MACCSkeys
from rdkit.Chem.EState import EStateIndices
from rdkit import DataStructs

from chemprop.featurizers.base import VectorFeaturizer
from chemprop.utils import ClassRegistry

print("### LOADED molecule.py ###", __file__)

logger = logging.getLogger(__name__)

MoleculeFeaturizerRegistry = ClassRegistry[VectorFeaturizer[Mol]]()


class MorganFeaturizerMixin:
    def __init__(self, radius: int = 2, length: int = 2048, include_chirality: bool = True):
        if radius < 0:
            raise ValueError(f"arg 'radius' must be >= 0! got: {radius}")

        self.length = length
        self.F = GetMorganGenerator(
            radius=radius, fpSize=length, includeChirality=include_chirality
        )

    def __len__(self) -> int:
        return self.length


class BinaryFeaturizerMixin:
    def __call__(self, mol: Chem.Mol) -> np.ndarray:
        return self.F.GetFingerprintAsNumPy(mol)


class CountFeaturizerMixin:
    def __call__(self, mol: Chem.Mol) -> np.ndarray:
        return self.F.GetCountFingerprintAsNumPy(mol).astype(np.int32)


@MoleculeFeaturizerRegistry("morgan_binary")
class MorganBinaryFeaturizer(MorganFeaturizerMixin, BinaryFeaturizerMixin, VectorFeaturizer[Mol]):
    pass


@MoleculeFeaturizerRegistry("morgan_count")
class MorganCountFeaturizer(MorganFeaturizerMixin, CountFeaturizerMixin, VectorFeaturizer[Mol]):
    pass


@MoleculeFeaturizerRegistry("rdkit_2d")
class RDKit2DFeaturizer(VectorFeaturizer[Mol]):
    def __init__(self):
        if multiprocess.current_process().name == "MainProcess":
            logger.warning(
                "The RDKit 2D features can deviate signifcantly from a normal distribution. Consider "
                "manually scaling them using an appropriate scaler before creating datapoints, rather "
                "than using the scikit-learn `StandardScaler` (the default in Chemprop)."
            )

    def __len__(self) -> int:
        return len(Descriptors.descList)

    def __call__(self, mol: Chem.Mol) -> np.ndarray:
        features = np.array(
            [
                0.0 if name == "SPS" and mol.GetNumHeavyAtoms() == 0 else func(mol)
                for name, func in Descriptors.descList
            ],
            dtype=float,
        )

        return features


class V1RDKit2DFeaturizerMixin(VectorFeaturizer[Mol]):
    def __len__(self) -> int:
        return 200

    def __call__(self, mol: Mol) -> np.ndarray:
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        features = self.generator.process(smiles)[1:]

        return np.array(features)


@MoleculeFeaturizerRegistry("v1_rdkit_2d")
class V1RDKit2DFeaturizer(V1RDKit2DFeaturizerMixin):
    def __init__(self):
        self.generator = rdDescriptors.RDKit2D()


@MoleculeFeaturizerRegistry("v1_rdkit_2d_normalized")
class V1RDKit2DNormalizedFeaturizer(V1RDKit2DFeaturizerMixin):
    def __init__(self):
        self.generator = rdNormalizedDescriptors.RDKit2DNormalized()


@MoleculeFeaturizerRegistry("charge")
class ChargeFeaturizer(VectorFeaturizer[Mol]):
    def __call__(self, mol: Chem.Mol) -> np.ndarray:
        return np.array([Chem.GetFormalCharge(mol)])

    def __len__(self) -> int:
        return 1
   
@MoleculeFeaturizerRegistry("switch_mol")
class SwitchMolFeaturizer(VectorFeaturizer[Mol]):
    """
    Unified molecule-level vector featurizer with per-feature boolean switches.
    Includes:
      - old features (morgan_binary, morgan_count, charge)
      - rdkit_2d as a single switch
      - your new 1-16 features (each as a switch)
    """

    def __init__(
        self,
        # ===== old (chemprop existing) =====
        use_morgan_binary: bool = False,
        use_morgan_count: bool = False,
        morgan_radius: int = 2,
        morgan_length: int = 2048,
        morgan_include_chirality: bool = True,

        use_charge: bool = False,

        # ===== rdkit_2d pack (single switch) =====
        use_rdkit_2d: bool = False,

        # ===== your new 1-16 switches =====
        # 1) MACCS "key #49" (single bit => 1 dim)
        use_MACCSkey_49: bool = False,
        maccs_key_number: int = 49,  # 1..166

        # 2) NumAliphaticRings (RDKit descriptor)
        use_NumAliphaticRings: bool = False,

        # 3) MaxAbsEStateIndex (RDKit descriptor)
        use_MaxAbsEStateIndex: bool = False,

        # 4) MorganFeature3Counts (hashed counts, useFeatures=True)
        use_MorganFeature3Counts: bool = False,
        morgan_feat_radius: int = 3,
        morgan_feat_length: int = 2048,

        # 5) RDKitFPBits-1285 (single bit)
        use_RDKitFPBits_1285: bool = False,
        rdkitfp_length: int = 2048,
        rdkitfp_bit_index: int = 1285,

        # 6) fr_allylic_oxid (RDKit descriptor)
        use_Fr_Allylic_Oxid: bool = False,

        # 7) MaxEStateIndex (RDKit descriptor)
        use_MaxEStateIndex: bool = False,

        # 8) SlogP_VSA1 (RDKit descriptor)
        use_SlogP_VSA1: bool = False,

        # 9) LabuteASA (RDKit descriptor)
        use_LabuteASA: bool = False,

        # 10) BCUT2D_MWLOW (RDKit descriptor)
        use_BCUT2D_MWLOW: bool = False,

        # 11) PEOE_VSA8 (RDKit descriptor)
        use_PEOE_VSA8: bool = False,

        # 12) VSA_EState2 (RDKit descriptor)
        use_VSA_EState2: bool = False,

        # 13-16 custom counts
        use_conjugated_double_bond_count: bool = False,
        use_alpha_beta_unsat_carbonyl_count: bool = False,
        use_aromatic_NO_count: bool = False,
        use_tertiary_carbon_count: bool = False,
    ):
        # store old
        self.use_morgan_binary = use_morgan_binary
        self.use_morgan_count = use_morgan_count
        self.morgan_radius = morgan_radius
        self.morgan_length = morgan_length
        self.morgan_include_chirality = morgan_include_chirality

        self.use_charge = use_charge

        # rdkit2d pack
        self.use_rdkit_2d = use_rdkit_2d

        # new 1-16
        self.use_MACCSkey_49 = use_MACCSkey_49
        self.maccs_key_number = int(maccs_key_number)

        self.use_NumAliphaticRings = use_NumAliphaticRings
        self.use_MaxAbsEStateIndex = use_MaxAbsEStateIndex

        self.use_MorganFeature3Counts = use_MorganFeature3Counts
        self.morgan_feat_radius = morgan_feat_radius
        self.morgan_feat_length = morgan_feat_length

        self.use_RDKitFPBits_1285 = use_RDKitFPBits_1285
        self.rdkitfp_length = rdkitfp_length
        self.rdkitfp_bit_index = int(rdkitfp_bit_index)

        self.use_Fr_Allylic_Oxid = use_Fr_Allylic_Oxid
        self.use_MaxEStateIndex = use_MaxEStateIndex
        self.use_SlogP_VSA1 = use_SlogP_VSA1
        self.use_LabuteASA = use_LabuteASA
        self.use_BCUT2D_MWLOW = use_BCUT2D_MWLOW
        self.use_PEOE_VSA8 = use_PEOE_VSA8
        self.use_VSA_EState2 = use_VSA_EState2

        self.use_conjugated_double_bond_count = use_conjugated_double_bond_count
        self.use_alpha_beta_unsat_carbonyl_count = use_alpha_beta_unsat_carbonyl_count
        self.use_aromatic_NO_count = use_aromatic_NO_count
        self.use_tertiary_carbon_count = use_tertiary_carbon_count

        # SMARTS for 14)
        self._patt_ab_unsat = Chem.MolFromSmarts("[C,c]=[C,c]-C(=O)[#6,#7,#8,#16]")

        # prevent duplicates with rdkit_2d
        if self.use_rdkit_2d:
            dup = []
            for name, enabled in [
                ("NumAliphaticRings", self.use_NumAliphaticRings),
                ("MaxAbsEStateIndex", self.use_MaxAbsEStateIndex),
                ("fr_allylic_oxid", self.use_Fr_Allylic_Oxid),
                ("MaxEStateIndex", self.use_MaxEStateIndex),
                ("SlogP_VSA1", self.use_SlogP_VSA1),
                ("LabuteASA", self.use_LabuteASA),
                ("BCUT2D_MWLOW", self.use_BCUT2D_MWLOW),
                ("PEOE_VSA8", self.use_PEOE_VSA8),
                ("VSA_EState2", self.use_VSA_EState2),
            ]:
                if enabled:
                    dup.append(name)
            if dup:
                raise ValueError(
                    "use_rdkit_2d=True already includes these RDKit descriptors. "
                    f"Turn OFF the individual switches to avoid duplicates: {dup}"
                )
        logger.info(f"DEBUG SwitchMolFeaturizer __init__ use_charge={self.use_charge}")


    def __len__(self) -> int:
        logger.info(f"DEBUG SwitchMolFeaturizer __len__ self_id={id(self)} use_charge={self.use_charge}")
        dim = 0

        # old
        dim += int(self.use_morgan_binary) * self.morgan_length
        dim += int(self.use_morgan_count) * self.morgan_length
        dim += int(self.use_charge)

        # rdkit2d pack
        dim += int(self.use_rdkit_2d) * len(Descriptors.descList)

        # new 1-16
        dim += int(self.use_MACCSkey_49)
        dim += int(self.use_NumAliphaticRings)
        dim += int(self.use_MaxAbsEStateIndex)

        dim += int(self.use_MorganFeature3Counts) * self.morgan_feat_length
        dim += int(self.use_RDKitFPBits_1285)

        dim += int(self.use_Fr_Allylic_Oxid)
        dim += int(self.use_MaxEStateIndex)
        dim += int(self.use_SlogP_VSA1)
        dim += int(self.use_LabuteASA)
        dim += int(self.use_BCUT2D_MWLOW)
        dim += int(self.use_PEOE_VSA8)
        dim += int(self.use_VSA_EState2)

        dim += int(self.use_conjugated_double_bond_count)
        dim += int(self.use_alpha_beta_unsat_carbonyl_count)
        dim += int(self.use_aromatic_NO_count)
        dim += int(self.use_tertiary_carbon_count)

        return dim

    def __call__(self, mol: Chem.Mol) -> np.ndarray:
        logger.info(f"DEBUG SwitchMolFeaturizer __call__ self_id={id(self)} use_charge={self.use_charge}")
        feats: List[float] = []

        # ===== old =====
        if self.use_morgan_binary or self.use_morgan_count:
            F = GetMorganGenerator(
                radius=self.morgan_radius,
                fpSize=self.morgan_length,
                includeChirality=self.morgan_include_chirality,
            )
            if self.use_morgan_binary:
                feats.extend(F.GetFingerprintAsNumPy(mol).astype(np.float32).tolist())
            if self.use_morgan_count:
                feats.extend(F.GetCountFingerprintAsNumPy(mol).astype(np.int32).astype(np.float32).tolist())

        if self.use_charge:
            feats.append(float(Chem.GetFormalCharge(mol)))

        # ===== rdkit_2d pack =====
        if self.use_rdkit_2d:
            rd2d = [
                0.0 if name == "SPS" and mol.GetNumHeavyAtoms() == 0 else func(mol)
                for name, func in Descriptors.descList
            ]
            feats.extend(np.array(rd2d, dtype=np.float32).tolist())

        # ===== new 1-16 =====
        # 1) MACCS key #49 (single bit)
        if self.use_MACCSkey_49:
            fp = MACCSkeys.GenMACCSKeys(mol)  # 167-bit
            arr = np.zeros((fp.GetNumBits(),), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(fp, arr)

            k = int(self.maccs_key_number)
            if not (1 <= k < len(arr)):
                raise ValueError(f"maccs_key_number must be in [1, {len(arr)-1}], got {k}")

            feats.append(float(arr[k]))

        # EState list once
        estate = EStateIndices(mol)

        # 2) NumAliphaticRings
        if self.use_NumAliphaticRings:
            feats.append(float(Descriptors.NumAliphaticRings(mol)))

        # 3) MaxAbsEStateIndex
        if self.use_MaxAbsEStateIndex:
            feats.append(float(max((abs(v) for v in estate), default=0.0)))

        # 4) MorganFeature3Counts
        if self.use_MorganFeature3Counts:
            fp = AllChem.GetHashedMorganFingerprint(
                mol,
                radius=self.morgan_feat_radius,
                nBits=self.morgan_feat_length,
                useFeatures=True,
            )
            out = np.zeros((self.morgan_feat_length,), dtype=np.float32)
            for k, v in fp.GetNonzeroElements().items():
                out[k] = float(v)
            feats.extend(out.tolist())

        # 5) RDKitFPBits-1285
        if self.use_RDKitFPBits_1285:
            rdk = Chem.RDKFingerprint(mol, fpSize=self.rdkitfp_length)
            arr = np.zeros((rdk.GetNumBits(),), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(rdk, arr)
            i = self.rdkitfp_bit_index
            feats.append(float(arr[i]) if 0 <= i < len(arr) else 0.0)

        # 6) fr_allylic_oxid
        if self.use_Fr_Allylic_Oxid:
            feats.append(float(Descriptors.fr_allylic_oxid(mol)))

        # 7) MaxEStateIndex
        if self.use_MaxEStateIndex:
            feats.append(float(max(estate, default=0.0)))

        # 8) SlogP_VSA1
        if self.use_SlogP_VSA1:
            feats.append(float(Descriptors.SlogP_VSA1(mol)))

        # 9) LabuteASA
        if self.use_LabuteASA:
            feats.append(float(Descriptors.LabuteASA(mol)))

        # 10) BCUT2D_MWLOW
        if self.use_BCUT2D_MWLOW:
            feats.append(float(Descriptors.BCUT2D_MWLOW(mol)))

        # 11) PEOE_VSA8
        if self.use_PEOE_VSA8:
            feats.append(float(Descriptors.PEOE_VSA8(mol)))

        # 12) VSA_EState2
        if self.use_VSA_EState2:
            feats.append(float(Descriptors.VSA_EState2(mol)))

        # 13) conjugated double bond count
        if self.use_conjugated_double_bond_count:
            cnt = 0
            for b in mol.GetBonds():
                if b.GetIsConjugated() and abs(b.GetBondTypeAsDouble() - 2.0) < 1e-6:
                    cnt += 1
            feats.append(float(cnt))

        # 14) alpha,beta-unsaturated carbonyl count
        if self.use_alpha_beta_unsat_carbonyl_count:
            if self._patt_ab_unsat is None:
                feats.append(0.0)
            else:
                matches = mol.GetSubstructMatches(self._patt_ab_unsat, uniquify=True)
                feats.append(float(len(matches)))

        # 15) aromatic N/O count
        if self.use_aromatic_NO_count:
            cnt = 0
            for a in mol.GetAtoms():
                if a.GetIsAromatic() and a.GetAtomicNum() in (7, 8):
                    cnt += 1
            feats.append(float(cnt))

        # 16) tertiary carbon count
        if self.use_tertiary_carbon_count:
            cnt = 0
            for a in mol.GetAtoms():
                if a.GetAtomicNum() != 6:
                    continue
                if a.GetHybridization() != Chem.rdchem.HybridizationType.SP3:
                    continue
                c_neighbors = sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() == 6)
                if c_neighbors >= 3:
                    cnt += 1
            feats.append(float(cnt))

        return np.array(feats, dtype=np.float32)
