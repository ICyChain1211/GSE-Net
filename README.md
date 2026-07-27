# GSE-Net

GSE-Net is a physical-graph spectral model for four-class cloud-phase classification from AGRI and selected GIIRS observations.

## Usage

```bash
pip install -r requirements.txt
```

Place five pre-built files named `fold1.feather` to `fold5.feather` in one data directory. Each file must contain `AGRI_BT_09` to `AGRI_BT_15`, `SAZ`, `lccs`, `SWC_Label`, and the 149 `giirs_lw_chXXX` columns defined in `gsenet/constants.py`. Labels are 1=CS, 2=IC, 3=WWC, and 4=SWC.

Run one strict 3/1/1 rotation:

```bash
python train.py --data-dir ./data --output-dir ./outputs --test-fold 1
```

Run all five rotations:

```bash
python run_five_fold.py --data-dir ./data --output-dir ./outputs
```

Data and pretrained weights are not included.
