The setup.ipynb has all the modules that need to be installed before running this tool.<br><br>
In src/config.py : <br>
a. add the API key to invoke the AI model (Note: this tool specifically uses Gemini models)<br>
b. can change the model name <br>
c. the tables to be joined are to be in HDFS, can alter the path using keys-TABLE1_PATH, TABLE2_PATH<br>
d. the results are given as a json file (join_result.json) in outputs folder, a visual option to view the results can be used by changing the key PLOT_ENABLED=True<br>
e. several other parameters can be configured: PROFILE_SEED (seed to get random values in the profile of every column),N_RANDOM_VALUES (number of random values added as part of the sample),NGRAM_SIZE (shingles size for column name matching)<br>
f. profile and decision cache can be disabled-enabled using USE_DECISION_CACHE,USE_PROFILE_CACHE (by default TRUE)
<br>
Spark configurations can be modified in the file \src\tools\sparkSession.py
<br><br>




