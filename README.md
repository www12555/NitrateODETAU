
## Directory Structure
```text
/       
├── dataset                    # Original data
├── logs
├── figures
├── weights 
├── model                   # Main structure of NitrateODETAU
├── prediction
├── cfg.py                 
├── flow.py                 # Train / validation / test flow logic
├── pipeline.py             # Main script
├── utils.py   
├── process_nh3.py              
├── process_nox.py                 
├── process_no2_o3.py                
├── process_nitrate.py                 
├── process_oh.py             
└── README.md       
```
## Requirements

- `torch`
- `numpy`
- `pandas`
- `tqdm`
- `matplotlib`

To install the main requirements:

```bash
pip install -r requirements.txt
```
## Dataset

- Pollutant Data:
  The air quality dataset can be downloaded at [EPA](https://aqs.epa.gov/aqsweb/airdata/download_files.html) and (https://edgar.jrc.ec.europa.eu).
- Global Meteorological Data: 
  You can obtain regional meteorological inputs by cropping the data from this [global dataset](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast)or(https://cds.climate.copernicus.eu/datasets).

## Prepare data
Use the script below to preprocess pollutant `.csv` files into model-ready tensors including GT pollutant tensor  and RBF-interpolated pollutant input:

```bash
python process_pollutant.py
```
By using preprocessing files to process the pollutant dataset and the meteorological dataset
`data/dataset/saved/normalization_params_.pt`.

## How to Run the Code
Run the code below to train and evaluate
```bash
python pipeline.py NitrateODETAU cuda:0 --dataset USA --il 12 --ol 4 
python predict_2019_forecast.py & python predict_2020_forecast.py