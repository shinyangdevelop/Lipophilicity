import pandas as pd
from rdkit import Chem
from mordred import Calculator, descriptors
import numpy as np
np.float = float


def main():
    df = pd.read_csv('Lipophilicity.csv')
    calc = Calculator(descriptors, ignore_3D=True)

    mols = []
    invalid_indices = []
    for idx, s in df['smiles'].fillna('').items():
        mol = None
        try:
            mol = Chem.MolFromSmiles(s)
        except Exception:
            mol = None
        if mol is None:
            invalid_indices.append(idx)
        mols.append(mol)

    valid_idx = [i for i, m in enumerate(mols) if m is not None]
    valid_df_idx = [df.index[i] for i in valid_idx]
    valid_mols = [m for m in mols if m is not None]

    # Mordred 계산
    desc_valid = calc.pandas(valid_mols)
    desc_valid.index = valid_df_idx

    desc_all = pd.DataFrame(index=df.index, columns=desc_valid.columns)
    desc_all.loc[desc_valid.index] = desc_valid

    result = pd.concat([df, desc_all], axis=1)
    result.to_csv('result.csv', index=False)

    if invalid_indices:
        print(f"잘못된 SMILES {len(invalid_indices)}개 발견:", invalid_indices[:5])

if __name__ == '__main__':
    main()
