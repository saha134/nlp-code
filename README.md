# nlp-code

## To run extension 2:
1) Go to Colab: https://colab.research.google.com/
2) Click `Upload Notebook`
3) Click `GitHub`
4) Paste the link to our repo in the url box: https://github.com/saha134/nlp-code
5) Click on the notebook `AutoDAN_Final_Project_Extension2.ipynb`
6) The rest of the instructions for running the code are in the notebook

#### Note: The Extension 2 directory contains another directory called `AutoDAN_FINAL_RESULTS`
It has 2 subdirectories
1) `With_Momentum_Preservation`. This directory contains these files:
- `ASR_with_preservation.png`: The final ASR percentage after running check_asr.py
- `llama2_0_normal.json`: The optimized prompts output after running autodan_hga_eval.py
- `llama2_0_normal_responses.json`: The responses from the target LLM using the optimized prompts after running get_responses.py 
2) `Without_Momentum_Preservation`. There are two directories in here. `First14_samples` containing the results for the first 14 samples used and `Last16_samples` containing the results for the last 16 samples used. Together, they represent the total n = 30 samples. The files found in each folder represent the same type of data reported above. 
