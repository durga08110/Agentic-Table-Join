# Agentic-Table-Join<br>
Determine which columns are joinable given two tables in HDFS using AI agents keeping reproducibility of outputs as the main focus <br>
Technologies used: PySpark, LangGraph,LangChain<br><br>
Have series of schema and value matching techniques exposed as tools (Pyspark operations) to the LLM.<br>
The LLM sees the data profiles of each column and decides which schema matching method to be called, later decides on the value matching technique, finally gives a series of joinable columns reasoning on the outputs of the tools<br><br>
Design decisions:<br>
1. To enforce the ordering used LangGraph to model this pipeline as separate nodes :<br>
Order: creating profiles-> cheap schema methods-> based on coverage of columns- decide to use costlier schema methods like embedding similarity->value matching-> final output.<br>
This avoids greedy batching of tool calls.<br>
2. To curb hallucination and ensure better reproducibility: <br>
The final LLM output includes reason before giving the joinable column names (structured chain of reason) <br>
Further, this is restricted to boolean fields like:<br>
JUDGMENT_FIELDS = [<br>
    "names_suggest_same_entity", (based on embeddings/column names)<br>
    "sample_values_look_same_domain", (based on sample values in the profile)<br>
    "value_overlap_supports_join", (based on value matching scores)<br>
    "join_cardinality_is_sane", (based on distinct ratio,value matching scores, join should be meaningful)<br>
]<br><br>
Improvements in reproducibility rates:<br>
1. Without pointers 1 and 2, the reproducibility in the outputs: 60-65%
2. With the changes done,reproducibility rates are about 88 % <br><br>

Tested the model against: biomedical datasets from NYU VIDA's data-harmonization-benchmark<br>
Embeddings model used: BAAI/bge-large-en-v1.5 (since tested this specifically with biomedical data)<br>
Cross encoder used for reranking: ms-marco-MiniLM-L-6-v2<br><br>

<b> <h3> STEPS TO SETUP AND RUN: </h3></b>
Setup- see setup folder<br>
To run- run main.py <br>









