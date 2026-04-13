## About
The global chemical landscape is expanding at an unprecedented rate: as of 2025, the Chemical Abstracts Service (CAS) has registered over 279 million compounds, yet fewer than 20,000 have undergone systematic toxicity evaluation. This gap poses substantial risks to human health—with chemical pollution contributing to billions of dollars in disease burden annually—and environmental stability, while traditional toxicity assessment methods are unable to keep pace. Conventional animal experiments are not only costly, time-consuming, and ethically controversial but also fail to reliably extrapolate toxicity data from model animals to humans, hindering translational relevance. Meanwhile, existing computational models—including quantitative structure-activity relationship (QSAR) approaches and state-of-the-art machine learning methods—remain dependent on target endpoint-specific training data, rendering them ineffective for novel endpoints, rare species, or human-related endpoints where experimental data is extremely limited.

To address these challenges, and building on our prior work in developing computational methods and a data platform TOXRIC for AI-aided drug design and compound analysis, we propose the EAMoE framework. This pioneering AI framework resolves the critical limitation outlined above through a novel intelligent triage learning mechanism, which fuses molecular representations with endpoint semantic information—encompassing test species, administration routes, and measurement indicators—via a stacked mixture-of-experts network. This design empowers EAMoE to extract transferable knowledge from cross-endpoint toxicity data, thereby enabling robust zero-shot acute toxicity extrapolation: accurate prediction for target endpoints without reliance on any labeled data specific to those endpoints. This capability is particularly transformative for human toxicity assessment, where ethical constraints and practical barriers severely limit the availability of experimental data. Importantly, it aligns with global regulatory initiatives (e.g., from the OECD, FDA, and EMA) that promote New Approach Methods (NAMs) to reduce dependence on animal testing, underscoring its translational relevance to clinical and public health practice.


This git repository contains the main source codes of EAMoE on ATD59 dataset.

## Code Environment
Please refer to the `requirements.txt`. Some main tools or libraries and their versions were listed below:
```
pandas==2.2.1
rdkit==2024.9.5
torch==2.8.0
tqdm==4.66.2
```

## Installation
```sh
git clone https://github.com/LuJiangTHU/Acute_Toxicity_FSL.git
cd Acute_Toxicity_FSL
```
Due to the large size of the molecular fingerprint file of compounds in the acute toxicity dataset, it cannot be directly uploaded to this git repository. So please download the `all_descriptors.txt` file from the following website (https://doi.org/10.6084/m9.figshare.27195339.v5) and place it in the directory of `./data/`

## Data Description
ATD59 is derived from the public TOXRIC database, a standardized toxicological resource tailored for compound discovery. This dataset features 59 distinct toxicity endpoints, encompassing 80,081 unique compounds and 122,594 usable toxicity measurements. Continuous values quantify these measurements, with all data normalized to a unified toxicological unit: -log (mol/kg), where greater values correspond to enhanced toxicity of the respective compound against a given endpoint. The 59 acute toxicity endpoints span 15 distinct species (mouse, rat, rabbit, guinea pig, dog, cat, wild bird, quail, duck, chicken, frog, mammal, man, woman, human), 8 unique administration routes (intraperitoneal, intravenous, oral, skin, subcutaneous, intramuscular, parenteral, unreported), and 3 distinct measurement metrics (LD50, LDLo, TDLo). Notably, each compound in the dataset possesses toxicity measurements for only a limited number of endpoints, leading to extreme sparsity: the missing rate of compound-endpoint measurements nears 97.4\%. Certain endpoints boast a substantial volume of toxicity measurements: mouse-intraperitoneal-LD50, for instance, contains 36,295 entries, mouse-oral-LD50 has 23,373, and rat-oral-LD50 includes 10,190. Conversely, other endpoints have merely ~100 measurements (e.g., frog-subcutaneous-LD50, mouse-intravenous-LDLo, rat-intravenous-LDLo). Of note, the three human-centric endpoints (human-oral-TDLo, woman-oral-TDLo, man-oral-TDLo) possess 140, 156, and 163 available toxicity measurements, respectively.

The acute toxicity intensity measurement values of the 80,081 compounds concerning 59 acute toxic endpoints were provided in the `./data/dataset.txt`. 

The molecular fingerprints or feature descriptors of the 80,081 compounds, such as Avalon, Morgan, and AtomPair, were given in the `./data/all_descriptors.txt`.


## Training
The `./config/cfg_MoETox_ZSL_xx.py` can be used to control the Zero-shot training or testing configurations including the network architecture, train/test fold files, type of molecular fingerprints, optimizer parameters, and random seeds, etc. 

In this repository, we gave all the 59 cfg files, corresponding 59 zero-shot target endpoints. 

Using the following command to train your EAMoE:
```sh
python train_zero_shot.py
```
This repository provides a code example using women-oral-TDLo as the zero-shot endpoint. To use other endpoints as the zero-shot endpoint, please modify the relevant endpoint configurations to your target endpoint in all scripts as needed.
Correspondingly, the logs produced from experiments, snapshots and the optimal model files will saved into `./experiments/cfg_MoETox_ZSL_xx`.


## Evaluating
After trained, you can use the `consensus_evaluation.py` to evaluate the acute toxicity prediction performance on the zero-shot endpoint:
```sh
python consensus_evaluation.py
```
The results will be saved as the form of tables and placed under the folder  `./table_results/`. 


