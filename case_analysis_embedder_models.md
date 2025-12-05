# Textwave Assignment Case Analysis

This document will walk through and analyze chunking strategies, generative model performance with and without RAG, reranker's effect on performance and quality, and optimizing the number of retreieved chunks for our model. 

# 1. Exploring Chunking Strategy Performance

The two primary chunking strategies compared for this assignment are fixed-length and sentence chunking strategies.

# Parameters Used
For Fixed Length Embedding:
("fixed-length", {"chunk_size": 256, "overlap_size": 64})
("fixed-length", {"chunk_size": 512, "overlap_size": 64})

For fixed length embedding, the chunk size is the number of characters to include per chunk to be evaluated. Overlap size is how many neighboring chunks overlap to give context.

For Sentence Length Embedding:
("sentence",     {"num_sentences": 3, "overlap_size": 1})
("sentence",     {"num_sentences": 5, "overlap_size": 2})

For sentence length embedding, num_sentences is the number of sentences to include per chunk and an overlap size refers to how many sentences to include for context. 

In order to examine the performance of the two embedding techniques, recall@k was recorded in which the fraction of questions where at least one of the top-k retrieved chunks was from the correct file.
Latency was also recorded to measure the efficiency of the chunking techniques and their tradeoffs. Below is a summary table listing the recall values of top k for k = 1, 3, 5, and 10. 
The reason I chose to use recall as my top choice metric for evaluating performance was because it provides insight to how often a chunk is surfaced from the correct document. Additionally, in this analysis phase, recall is more important as we are evaluating the retreiver and want to ensure the correct document is present in the top-k results returned for each question. In other words, recall@k measures the fraction of questions for which at least one of the top-k retrieved chunks comes from the gold ArticleFile. As long as the correct document appears somewhere in that small candidate set, downstream components still have a chance to produce the right answer, so maximizing recall is the most critical objective at this stage.

![alt text](analysis/images/image1.png)

(Table 1. Recall of Fixed Length and Sentence Length Chunking Strategies)

![alt text](analysis/images/graph1.png)

(Graph 1. Recall and Latency of Chunking Strategies)
(Red dashed line is latency curve)

From the results shown, the recall rate of sentence length chunking at num_sentences = 3 and overlap = 1,  likely due to the increased context given from grouping more sentences together, which allows the embedding model to capture richer semantic information and makes it more likely that at least one retrieved chunk overlaps with the content of the correct document. For parameters num_sentences = 5 and overlap = 2, I believe the comparitivley lower recall rates are due to overcontexualizing chunks, blending multiple facts and topics which can dilute answers with irrelevent information.
At k = 1, the performance as to be expected was low due to the difficulty of ranking a single, highly specific chunk from the correct document at the very top as well as likely semantically similar chunks competing in the index.

The shortcomings of this approach is that we treat a retrieved chunk as relevant if it comes from the same ArticleFile as the correct label. This ignores intra‑document localization (for example retrieving the wrong paragraph from the correct file still counts as a hit).
It also assumes each answer exists in exactly one file and that filenames uniquely represent ground truth. In practice, answers can span files and position matters. Better evaluations include sentence/phrase overlap, span‑level metrics, or answer‑aware scoring.

# Index Strategy Comparison

Next, various FAISS indexing strategies were looked at including bruteforce, hnsw, and lsh indexing. 
The index analysis uses the best performing chunking strategy which was determined to be sentence length embedding with {"num_sentences": 3, "overlap_size": 1}. 
For indexing, cosine metric is being used as it is well-suited for sentence embeddings, focusing on the angle (direction) between vectors rather than their magnitude, which makes retrieval robust to scale differences and better aligned with semantic similarity between chunks and queries.

# Parameters Used

An index grid was used representing the three indexing strategies evaluated: Brute Force, HNSW, and LSH, along with their hyperparameters.

![alt text](analysis/images/image2.png)

(Table 2. Showing Index Grid of Indexing Strategies and Hyperparameters)

- Brute force method does not require any hyper parameters as we simply doing an exact search of all vectors present.

- HNSW is a graph-based approximate nearest neighbor index.
    - Hyperparameter M is the max number of neighbors per node. This is set to 32 in my configuration which is a dense setting, prioritizing quality but having the tradeoff of increasing memory usage.
    - efConstruction is the parameter used when building the index. The parameter controls how many nodes HNSW should consider when inserting a new point. A high ef value increases work time per insertion while a lower one will have a faster build time but likely worst recall at query time. I went with a value of 60 to provide a reasonably thorough build that did not have an overly extreme runtime due to system limitations.
    - Lastly for HNSW, efsearch controls the size of the internal candidate list HNSW keeps while exploring the graph. I have this tuned to 64, giving a thorough search to prioritize recall over latency.

- LSH maps each high-dimensional vector (which would be the chunk embedding) to a binary hash code. The only parameter tuned here is nbits, which controls have many bits to use in the binary hash. I have this set to 256 bits which leans towards stronger recall and low collision chance as opposed to extreme latency. 

An important note for hyperparameter tuning was that I tried to minimize runtimes to less than two hours due to the signifigant runtimes I was experiencing. This led me to lower some of my parameters to ensure I could complete tasks in a timely manner.

# Results of Indexing Strategies using Sentence Length Chunking

![alt text](analysis/images/image3.png)

(Table 3. Results of Indexing Strategies)

![alt text](analysis/images/graph2.png)

(Graph 2. Graphing of Indexing Recall and Latency)

Overall, all three indexing strategies had a relativley similar recalls with HNSW being particularly better at lower k. Bruteforce has the highest latency, which is to be expected as it performs an exact search over every vector in the index for each query. In contrast, HNSW and LSH use approximate search structures that prune the search space, leading to slightly lower latencies. Among them, HNSW offers the best trade-off: it achieves the highest recall at each k while still being faster than Bruteforce, whereas LSH is marginally faster but sacrifices more recall. As k is higher, recall begins to level out as the correct chunks are likely already found.


# Reranker Analysis

![alt text](analysis/images/image4.png)

(Table 4. Results of Reranking)

After selecting the best chunking strategy and base index (HNSW with cosine similarity), I introduced a second stage that reranks the top-k candidates returned by the index. The goal of this stage is to improve the ordering of retrieved chunks so that those whose text is most similar to the question are promoted to the top of the list.

# Reranking Pipeline, Constraints, and Methodology 
- Base retrieval.
For each question, I first use the HNSW index to retrieve the top 25 chunks based on embedding similarity. This step is identical to the index comparison: the question is encoded with the SentenceTransformer, and HNSW returns a ranked list of of {distance, index, metadata}.

- Extract candidate texts.
From the metadata, the raw chunk texts for these 25 candidates are collected and become the input to the reranker.

- Apply a reranker.
The reranker is then applied which reorders these 25 candidates purely based on their lexical similarity to the question. The code supports several types including tfidf, bow, hybrid, sequential, and cross_encoder via a get_reranker factory. 

# Note on Constraints of Rerank testing
Although the codebase supports additional neural rerankers (hybrid, sequential, cross-encoder), analyzing all of these became unfeasible due to high runtimes and constant mistral API timeouts during my testing phase. Therefore, the experiments reported here focus on the two lexical rerankers: TF-IDF, Bag-of-Words (BoW), Hybrid, and Sequential.

- Rebuild metadata and evaluate.
The reranker returns the reranked texts, indices into the original candidate list, and the distances or similarity scores.
These indices are then mapped back onto the original metadata list to obtain a reranked list of chunks

Using this new ordering,  recall@k is recompoted for k@(1, 3, 5, 10), counting as correct whenever at least one of the top-k reranked chunks comes from the correct ArticleFile. Latency for the reranking step is also recorded.

TF-IDF, Bag-of-Words (BoW), Hybrid, and Sequential rerankers were used to keep the reranking stage lightweight and independent of GPU/transformer dependencies.A simple _SimpleReranker class using scikit-learn.

# HNSW and TF-IDF with Reranker
Compared to using the HNSW index alone, adding a lexical reranking stage leads to a clear improvement in recall with the tradeoff of higher latency. TF-IDF reranking achieves the highest recall@k across all cutoffs, nearly doubling recall@5 relative to the base index, while adding only a few milliseconds of latency per query. BoW reranking is slightly faster but consistently slightly underperforms compared to TF-IDF, indicating that TF-IDF weighting is beneficial for prioritizing chunks that contain more abstract terms from the question.
Sequential also had strong recall at all k's, but had a much higher latency as compared to TF-IDF which is why I am considering TF-IDF as my strongest overall reranker. 
Hybrid actually did have the highest accuracy, but the latency was the highest of all rerankers, making the tradeoff not worth it as the incremental recall gains over the cheaper methods (like TF-IDF) are small compared to the substantial increase in response time.

![alt text](analysis/images/graph3.png)

(Graph 3. Recall and Latency of rerankers)

# 2. Generative Model Performance Comparison

The performance of the mistral-small and mistral-medium models were analyzed without RAG. Due to difficulties surrounding long runtimes and API timeouts, the mistral-large model is out of scope for this analysis.

# Metrics Used

In order to evaluate performance, I looked at three key metrics: EM (exact match), F1 (prediction vs correct answer), and transformer match. 
Initially, I found it difficult to gather informative metrics as my models were very low performing, so I included the transformer match metric to capture a less strict semantic notion of similarity between the model’s answer and the ground truth even when the wording or exact tokens did not line up.
EM is the strictest metric I used, and overall I did not find it very informative for this task because the model almost never produced answers that were exactly identical to the reference. In practice, even reasonably good answers tended to differ in wording, ordering, or extra filler text, which causes EM to be 0 despite overlap in meaning. As a result, EM mostly acted as a sanity check confirming that stand-alone generation is very far from perfectly reproducing the correct answers, but it was not useful for distinguishing between partially correct and completely incorrect responses. For the rest of the analysis I relied more on F1 and transformer match, which capture graded similarity and give a more nuanced view of model performance.

## How Metrics are Gathered
In my pipeline, both predictions and ground truth strings are normalized and tokenized into words. The edge cases are then analyzed, being that if both are empty (F1 = 1), then they match, and if one is empty, then there is no match (F1 = 0). 
The word overlap between both strings is then analyzed, and from this overlap precision and recall are gathered to give the F1 score. 
So in practice, a higher F1 means the model’s answer shares more important words with the reference answer, even if it is not exactly the same string.

For measuring transformer match, A pre-trained DistilBERT-based “answer equivalence” model is used to compare the model’s predicted answer, the ground truth answer, and the original question.
This model outputs a single similarity score that reflects how semantically close the two answers are in the context of the question.
A higher transformer match score means that, according to the transformer, the model’s answer means roughly the same thing as the ground truth answer, even if the wording is quite different.

# Methadology and Constraints

In order to evaluate generative model performance without RAG, the question.tsv file was used to extract 3 fields: Question, Answer (Ground truth), and DifficultyFromAnswer (difficulty label).
I evaluated only on the Easy, Medium, and Hard difficulties with my goal being to reduce runtime as well as a more simplistic interpretation of results.
The QAGeneratorMistral wrapper was used to complete this task, and no retrieved context was passed making it so that the query process was as follows: 
- Model recieves the question text and must answer from its own paremetric knowledge.

The biggest constraints in my analysis of model performance was that I encountered API timeouts which at times skipped over questions due to the lack of a response. This was necessary to not hang up model execution as it ran, and can be potentially improved with better rate limiting and batching strategies and running on smaller subsets of questions in the future. 

## Parameters Used

Both models were ran through the same parameters, with fixed temperature = 0.2 for stable answering across runs. 
I kept other parameters like top-p and max tokens as QAGenerator Mistral defaults for my testing to keep a steady baseline for further tests.
The prompt structure used is as follows: 

"Provide clear, concise, and full-sentence answers."

This prompt structure benefits analysis as it ensures performance differences are from the model rather than prompt engineering. 

# Results Analysis

![alt text](analysis/images/image5.png)

(Tables 5. Overall Model Performance and Difficulty Stratified Model Performance)

![alt text](analysis/images/graph6.png)

(Graph 5. Overall Generative Baseline Performance)

From the results, while performance was poor for both models, mistral-small performed signifigantly better. F1 was around .12 for the small model while the medium model had about half with an F1 score of 0.06. A more interesting and somewhat informative metric to examine is the transformer match score which saw the medium model having a slight edge, signifying that even though its F1 was worse, its answers were sometimes judged as slightly closer in overall meaning to the ground truth responses.
This suggests that mistral-small tends to produce answers with more shared wording and key phrases (given by the higher F1), while mistral-medium occasionally produces paraphrases that look slightly more semantically aligned, even if they don’t match the reference tokens as well. However, given how low all EM and F1 scores are overall, both models are struggling to answer these questions from parametric knowledge alone.

![alt text](analysis/images/graph4.png)

(Graph 4. F1 Scores by question difficulty)

As displayed in the graph above, mistral small had higher F1 for all question difficulties, which in other words means there was more word overlapping with the ground truth answers. 
These results go against the expected performance of predicted results, being that the easier questions had the lowest F1, the medium had the highest F1, and the harder questions were in the middle. 
## Exploring reasons for counter intuitive F1 results

I believe that this may be due to the fact that questions were human labeled, making the difficulty not necessarily corospond directly to how difficult the mistral models score them with no context.
Additionally, the use of token level F1 analysis may not be ideal in measuring performance as upon further analysis of the question and ground truths, the correct answers differ in length depending on difficulty.

![alt text](analysis/images/image6.png)

(Table 6. Average length of answers by difficulty)

This table shows how the length of a response differs significantly depending on question difficulty, meaning that by using token-level F1, there is implicit bias on the metric: it is much harsher on the very short “easy” answers where any extra words hurt precision and more forgiving on longer medium/hard answers, which helps explain why medium questions end up with higher F1 despite being labeled as more difficult.
In the future, this can be rectified by normalizing evaluation by answer length so that one-word easy answers are not penalized more heavily than longer medium and hard answers.

![alt text](analysis/images/graph5.png)

(Graph 5. Transformer match score by question difficulty)

The transformer match score experiences a steady decline from easy to hard, signifying that as the questions get harder, answers are less semantically similar to the ground truth even if there are more shared words (as suggested from the F1 score results). 
For easy and medium questions, the small mistral model performed stronger, while the medium slightly overtakes the small model on the hard questions. 
So overall, the two models are quite close, with a small advantage to the medium model on easier questions, but both degrade noticeably as difficulty increases.

Overall, I consider the mistral small model as the winner from this analysis due to its consistently higher F1 scores across all difficulty levels, comparable (and sometimes better) EM, and similar transformer-match scores to the medium model, all while using a smaller, cheaper model footprint.

# 3. Retrieval-Augmented Generative Model Performance Comparison

For the next stage of the analysis, RAG is used on the mistral small and medium models with a reranker. To evaluate, the best indexing and chunking strategies from previous tasks were used.
Best chunking strategy: Sentence Length Chunking with parameters: {'num_sentences': 3, 'overlap_size': 1}
Best indexing strategy: HNSW with cosine metric with the following hyperparameters: 
{M = 32, efConstruction = 60, efSearch = 64}.

## RAG Pipeline

For the RAG analysis, the sentence transformer embedder was used. 
The top 10 most similar chunks from the index were used as context when answering a question.
RAG prompt is built that:
- Concatenates the retrieved chunks into a single context block.

- Instructs the model: “Use ONLY the information in the context below to answer the question. If the answer cannot be found, reply I don't know.”

The same metrics of EM, F1 and Transformer match are then used when evaulating the generative model performance without rag are then used for comparison.

This gave me a rag dataframe with one row per (question, model) pair.
Because the same scoring functions and difficulty labels are used from Task 2, the RAG results are directly comparable to the stand-alone baseline.

# Results Analysis and Comparison (RAG vs no RAG)

![alt text](analysis/images/image7.png)
![alt text](analysis/images/image10.png)

From the summary results, we can see that RAG improved metrics by a large amount for both the small and medium models.  
Consistent with Task 2, the small model achieved higher EM and F1 than the medium model, even when both have access to the same retrieved context. This suggests that, on this dataset and prompt, the smaller model is better aligned with the short style answers we’re evaluating against, whereas the medium model may be producing more verbose or paraphrased answers that can hurt token-level F1 and EM.

(Table 7. Overall Metrics of Model Performance with RAG)

![alt text](analysis/images/image8.png)
![alt text](analysis/images/image9.png)

(Table 8. Model performance by difficulty with RAG)

![alt text](analysis/images/image11.png)

(Table 9. Model performance by difficulty without RAG from task 2)

When comparing by difficulty, RAG consistently improved metrics for all models and difficulties. This suggests that supplying grounded document context helps the models answer more reliably, especially for medium and hard questions that may require specific facts by reducing hallucinations and helping the generations to get closer to the reference answers.
Just like in Task 2, F1 is lowest on “easy” questions and highest on “medium”, which is somewhat counter-intuitive. Earlier analysis showed that “easy” questions often have very short reference answers (1–2 tokens), while medium/hard answers are longer. Token-level F1 is harsher on very short answers (any extra tokens hurt precision) and more forgiving when answers are longer, which partially explains why medium questions can achieve higher F1 even though they are labeled as more difficult.
Transformer_match scores remain substantially higher than F1 across all difficulties ( around 0.7–0.8 for easy/medium), suggesting that many answers are semantically close but not exact text matches.
The EM metric signifigantly improved with RAG, indicating that with additional retrieved context, models are able to produce strings that match the ground truth exactly.  

## Graphical Comparison of Performance

![alt text](analysis/images/graph7.png)
![alt text](analysis/images/graph6.png)

(Graphs 6 and 7. Comparison of RAG vs no RAG performance)

Overall, mistral-small performed better than the medium model. The highest metrics were recorded for mistral-small model when answering medium difficulty questions, reaching an F1 of about .37, which is about a .20 increase from testing without RAG. 

# 4. Reranker Performance Comparison

In this part of the analysis, we are analyzing the mistral small and medium models with rerankers implemented. 

## Parameters and Pipeline
For reranker analysis, I kept the retrieval and generation setup the same, but changed how the top-k chunks are ordered before being sent to the model. These are fixed for analysis:
Best chunking strategy: Sentence Length Chunking with parameters: {'num_sentences': 3, 'overlap_size': 1}
Best indexing strategy: HNSW with cosine metric with the following hyperparameters: 
{M = 32, efConstruction = 60, efSearch = 64}.

For each question, I am retrieving 25 candidate chunks from the index. I am still only using the top 10 chunks, however. This modification gives a higher chance for relevent chunks to be pulled to improve reranking, which may give the tested rerankers more impact on performance. This does come at a tradeoff, however, of higher latency as more work is being done to find the best chunks for reranking. 

The rerankers tested were BoW, TF-IDF, Sequential, and Hybrid.

![alt text](analysis/images/image12.png)

(Table 10. Overall Metrics of Models on the Tested Rerankers)

## Overall imapct of Rerankers
### Medium Model
![alt text](analysis/images/image13.png)

(Table 11. Overall Metrics for Medium Model)

![alt text](analysis/images/graph8.png)

(F1 for Mistral Models with rerankers)

Taking a closer look at the overall results for the medium model, we can see that the f1 scores are all very similar to one-another, with the hybrid being slightly ahead. All rerankers had an F1 and transformer match score that was higher than no reranker, indicating that rerankers id improve performance. This increase, however, was slight, and with the added latency, I would not implement rerankers unless further tuning was done such as further adjusting reranker hyperparameters (e.g., retrieval k, tf–idf weights, or sequential thresholds) to improve metrics. 

### Small Model
![alt text](analysis/images/image15.png)
![alt text](analysis/images/image14.png)

(Table 12. Overall Metrics for Small Model)

For the small model, performance metrics are higher than the medium model, almost achieving transformer match scores of about .7 and higher and with F1 scores close to around .2. 
Comparing the model with rerankers to none, there is a consistent performance improvement. As compared to the medium model, applying rerankers appears to have a higher increase in performance. This may be due to the small model being more sensitive to the quality and ordering of the retrieved chunks as when rerankers push the most relevant passages to the top of the context, the weaker base model benefits more, whereas the medium model can already deal better with slightly noisy context and therefore sees a smaller relative gain.
The best reranker for the small model was the sequential reranker, with the hybrid reranker being extremely close behind. The difference between the two is so close that I would treat them as effectively indistinguishable in practice and choose between them based on secondary factors like latency.

## Results by Difficulty

As I tested 4 rerankers and no reranker on easy, medium, and hard questions, the results table is long and noisy for the purposes of this case analysis. In order to make this document readable, I will discuss more relevant rows that give a clear picture of the main patterns, highlighting the best-performing configurations and performance drop offs rather than exhaustively walking through every individual combination.
The full table of tested rerankers by difficulty is located in task4.ipynb.

![alt text](analysis/images/graph9.png)

(Graph 9. F1 by question difficulty)

For the medium model, the largest gains were seen on the medium and hard questions where retrieval quality matters, while small questions have the smallest performance gain. 

![alt text](analysis/images/graph10.png)

(Graph 10. Medium Model Change in F1 with Reranker Compared to None)

For the small model, reranker gains are more signifigant by difficulty. On medium questions, F1 rises from about 0.33 (no reranker) to 0.36–0.37 with rerankers, and on hard questions it increases from around 0.26 to about 0.29–0.30. Here, reranking appears to be more beneficial as the small model seems to rely more heavily on being given the most relevant chunks in its prompt. 
Among the rerankers, sequential and hybrid are consistently at the top, with BoW and TF-IDF close behind. Overall, however, there is no dominant reranker.

![alt text](analysis/images/graph11.png)

(Graph 10. Small Model Change in F1 with Reranker Compared to None)

For both small and medium, BOW appeared to have the smallest change in performance from no reranker, while tfidf had the highest change, although it still did not outperform hybrid and sequential rerankers.

## Finding the Best Rerankers

![alt text](analysis/images/image16.png)

![alt text](analysis/images/image17.png)

(Tables 13. and 14. Medium Model performance by Difficulty for Hybrid and Sequential rerankers)

![alt text](analysis/images/image18.png)

![alt text](analysis/images/image19.png)

(Tables 15. and 16. Small Model performance by Difficulty for Hybrid and Sequential rerankers)

mistral-medium model:
The hybrid reranker is the best overall choice. It has the highest EM and F1 as well as strong transformer match score, so it’s the best performer for the medium model.

mistral-small model:
The sequential reranker is the best choice. It gives the highest F1 and transformer_match for the small model, with EM very close to the other rerankers, so it’s the most reliable improvement over the no-reranker baseline.

# 5. Optimizing the Number of Retrieved Chunks (Parameter Configuration)

For the last stage of analysis, the number of relevent context chunks is compared to see effects on performance.

## Methadology

To analyze the optimal number of retreived chunks, I fixed the architecture to the best configurations found in previous analysis tasks. 
The following parameters were used:
Chunking: {sentence-based, 5 sentences with overlap 2}
Index: HNSW (cosine) with {M=32, efConstruction=60, efSearch=64}
Reranker: {hybrid reranker}
Generator model: {mistral-small-latest}

### Pipeline

For my pipeline, I searched the HNSW index for the top 25 candidate chunks. 
I then used the hybrid reranker to order the 25 chunks be relevence.
The context size m was set to {1, 3, 5} for my testing purposes with the goal of having sufficient sizes to capture any patterns, but without introducing extreme runtimes. 
After taking the top M chunks, mistral-small was used and the same metrics of F1, EM, and transformer match were used. 

Instruction Prompt used: “You are a QA assistant. Use ONLY the context below to answer the question”
I chose this prompt to get the model to clearly answer questions and to use the context provided to answer questions rather than any other source. This also gets the model to treat retrieved chunks as the source of truth, forcing the model to ground its answers in the retrieved chunks.

## Results Analysis

![alt text](analysis/images/image20.png)

(Table 17. Metrics of mistral-small hybrid reranked at m = {1, 3, 5})

From the results table, the most significant performance change was at m = 1 to m = 3. Overall, all of the m values I tested had lower metrics than the m = 10 setting from the previous reranker analysis, suggesting that generally a higher m will lead to better performance because the model sees more relevant evidence in its context window, increasing the chance that the correct answer is present and can be matched at the token level, even though this comes at the cost of longer prompts and more potential noise.
At m = 1, very little context is being given to the model which appears to effect the performance as the model recorded its lowest metrics. 
Interestingly, however, at m = 5, the model does not appear to have higher performing metrics, instead slightly decreasing in all areas as compared to m = 3, suggesting that there may be less relevent chunks being pulled in.  As more context is added, the prompt likely becomes more diluted with partially related or off-topic passages, making it harder for the model to focus on the key evidence and sometimes pushing the correct answer out. 

![alt text](analysis/images/image21.png)

(Table 18. mistral-small model with hybrid reranking and m = 10)

Based on the m values tested, 3 chunks performed the best, however, from previous task analysis, m = 10 yielded the highest results.
This observed behavior is very closely tied with the properties of the dataset being used. Many of the ground truth (especially for the easy questions) are single words or short phrases while the supporting information can spread across many chunks in the document. Pinpointing the general spanning of information should have a big effect on performance. 
Additionally, I am using sentence level chunking with overlap meaning that the context around the answer may be split across several chunks. Smaller m values risk only seeing part of the entire context. At m = 10, the model more often sees enough surrounding context to reconstruct the correct answer.
Overall, my findings suggest that for this particular corpus and retrieval setup, m = 10 is the best trade-off as it offers noticeably better EM/F1 than m = 1, 3, or 5. On a different dataset with longer documents, more noise, or a stricter latency budget, the optimal m might be smaller, but here the evidence points clearly toward using a relatively larger m to compensate for imperfect retrieval and scattered evidence from corpus documents.

