# Case Analysis 

# Analysis and Comparison of Model Performance

Two models tested were casia-webface and vggface.

To do this, I measured various key metrics listed below.
# Key Metric Overview
1. The Mean Reciprocal Rank (MRR): For each probe, find the rank (r) of of the first correct identity in the returned list. We take 1/r, and then averge over the probes to find the result.
2. The Mean Average Precision (MAP): The AP for a single probe is the mean of precision@k at every rank k where a relevent item appears. Focus on finding correct identity early in sequence.
3. Hit@1, 3, and 5: This is the top-K accuracy. This is the fraction of probes where the correct identity appears anywhere in the top K. Hit@1 is a strict top 1 accuracy where the correct identity is the first result, with each @x greater than 1 getting less strict. 
4. nDCG@1, 3, 5 (normalized discounted cululative gain): This is a rank aware score that gives higher credit to the model for putting relevent items higher, with a log discount as rank increases. 

# Pretrained Dataset Comparison

![alt text](Images/image1.png)

(Table 1. performance metrics summary for casia-webface and vggface)

From these metrics, the winner appears to be vggface2. While both faced slight to moderate dips in performance when augmentations were applied, vggface2 performed stronger in every category. These results show how the vggface2 weights are more robust due to them being trained on a larger and more varied dataset. Images in the vggface2 training set most likely included messier augmentations, which allowed for stronger embeddings resistant to noise. 

From these results, I believe that vggface2 has tighter clustering which pushes correct identifications higher in the ranking, thus which is why there is a higher hit@1 and MRR. 
An important note is that the same preprocessing, cosine distance, and brute force FAISS were done on the dataset, meaning that we can be sure that the difference in metric performance is due to the weigths behind the pretrained data. 
I would use vggface2 weighting for larger and unclean datasets which are typically seen in real world applications. 

# Threshold Design

 ## Reaching 1 billion images

As we do not have 1 billion images locally, this requirement was met by extrapolating with transparent calculations. I first built three indexes (Brute Force, HNSW and LSH) and measured each for accuracy, query speed, and memory usage on our dataset. Brute Force was treated as the ground truth, and I computed recall@K for HNSW/LSH relative to it. I then scaled those measurements using the known embedding size (512 floats ≈ 2 KB per image) to estimate memory and latency trends at the billion-image scale.

In summary, the method to estimate performance at 1B images was to measure locally, use Brute Force as the accuracy reference, and then project to 1B using the per-vector size and index overheads to derive expected memory and speed.

# Results Summary

![alt text](Images/image2.png)

(Table 2. Results showing build comparisons between three methods and scaling memory estimates)

Three indexes built - compared against same data.

From the results, we can see this as:

- HNSW matches brute-force accuracy on the dataset (recall@1/5/10 = 1.000/1.000/1.000), but answers in ~0.015 ms/query. That means we don’t need to scan every vector to get the same answers.

- LSH is faster and smaller ( about 0.008 ms/query, ~ 0.5 MB), but shows an accuracy drop (recall@1 = 0.895), which displays the speed and quality trade-off from approximation.

- In the billion-scale estimate, storing raw 512-D float32 vectors costs approximatley 1.86 TB for brute force and approximatley 1.98 TB for HNSW (vectors + graph). The main issue for brute force is the poor latency scaling: it is O(N), meaning it must compare against all 1B vectors, while HNSW is sublinear (O(log N) with efSearch), so it remains queryable at scale.

- Although brute force is exact, our results show you can get the same accuracy with HNSW but with orders-of-magnitude, better query time, and scalable behavior, thus brute force becomes impractical at 1B images.


# Analysis Number of Identities Returned

In this part of the analysis, we are searching for the smallest Top-N that gets correctly identified. We are searching for the minimum number of results to return so that the correct identity appears in the list at least X% of the time (which is our target coverage).

The approach to this task is that given a target coverage (e.g., 95%), we will search for the smallest k such that Hit@k (the fraction of probes where the correct identity appears in the top-k results) is at least 95%. 
In practice: we run searches once per probe up to a max k, compute Hit@1, Hit@2,..., and pick the first k where the curve reaches the target—that k is our final Top-N.

![alt text](Images/image3.png)

(Table 3. Recommended top-N per model)

In this table, we can see:

- HNSW has the same recall as bruteforce, meaning it would be optimal to use in a larger dataset without sacrafising speed. 
- For weight trainings, VGGFace2 performs stronger when k is smaller (Hit@1: 0.904), ranking correct identities higher on average. 
- LSH overall performed worst at smaller k than the other models, but begins to improve moderatley as k is increased. This suggests that LSH is best used as a fast, memory-light candidate generator rather than for pure accuracy. 
- Overall, the results achieved were expected as if k is increased, then the correct identity has more opportunity to appear as it is less strict. None of the tested training weights with models was actually able to reach the 95% target, althought, as k is increased, then we would have eventually found it. This means we need to return a larger list to meet 95% coverage, which would be about top 50. Additionally, the target could also be reduced.

# Optimize the Number of Images in Gallery

Next, we analyze the measure of performance change as more images per identity are added to the gallery.

In order to ensure fairness:
- Same probes for all m. This is done by creating a fixed order of images for each person once and ensuring it is never changed. These probe images are kept seperate from the gallery images so the system does not see them during indexing.
- Thus, when different m values are tried, the same probes are used everytime. This gives a realistic evaluation of model performance.
- Additionally, there is consistent preprocessing and a balanced probe count per identity that ensures each identity contributes the same number of probes if possible. 
- There is also exclusions if an identity lacks enough m gallery images, then they will not be tested for m greater than what they have - thus they are left out of evaluation. This keeps test sets consistent for analysis.

# Results

![alt text](Images/image4.png)

(Table 4. Hit@1/5/10 at m values 1 - 5)

This table allows us to evaluate the retrieval quality at different m values. 
- The two pretrained weightsets and the three index types are compared.
From the results, we can see:
- For CASIA-WebFace, there is a large increase from m = 1 to m = 2, and a more small gradual increase, and then a plateu at m = 3 , 4, and 5.
- For VGGFace2, the results are slightly improved, but similarly plateaus at m = 4 and 5. Interestingly, there was no change from m = 2 to m = 3, but there was a slight bump for m = 4. 

- From these results, we can see that Adding one more photo per identity (m:1 to 2) removes most of the misses.
- Second or third image captures pose/lighting variation and stabilizes the identity cluster.
- After m equals approximatley 3, there is diminishing returns to where extra images barely makes a difference while memory and cost keep growing.
- From these results, I would recommend staying at m = 2 for the best trade off as the most signifigant increases in performance.
- Overall, by increasing m, the model is being given more examples of the same identity. In datasets with high variance and augmentation, increasing m would help greatly as more samples are being looked at ideally with greater variation. When m = 1, there runs a great risk of getting a misrepresentative image that reduces performance, thus why performance on one m was so low for both training weights. 

# Estimating Uncertainty and Robustness

To measure uncertainty, the top 1 and 2 similarities, their margin (top 1 - top 2), the rank of true identities, and whether the top-1 was correct was determined for each probe. These were aggregated per identity to determine hard identities.
Because we are using cosine similarity, a smaller marigin means that the top 2 candidates are almost tied. This is an indicator of uncertainty, and be calculating it, we can better flag harder identities.

There are two main strategies being tested for results:
Probes are made more reliable with test-time augmentation (TTA) which is done to stabalize the final vector by changing the original image orientation and averaging the original and differently orientated image embeddings. 
Additionally, the returned list size is adapted using a confidence margin. Short lists when sure, longer lists when unsure to boost overall coverage without changing the gallery. If the margin is greater than or equal to the threshold, then the top-x amount can be returned. If not, then top-50 will be used and returned. 

# Results of worst and best identities found

![alt text](Images/image5.png)

(Table 5. Worst and Best identities found)

- In this table, acc@1 is being evaluated. This is the fraction of that persons probes where the correct ID was ranked number one. In this test, n = 3.
- There is also a mean margin which represents model confidence in predictions. Generally, a smaller marigin indicates greater uncertainty. This is indeed shown by the results as the best identitified people had signifigantly larger margins than every person who was identified as "worst identities". 
- Reasons for greater uncertainty in can be due to probe vs gallery mismatches due to various augmentations, the presence of potentail look alikes, and low image qualities. If robustness is increased through means such as increased sampling for identities, then uncertainty should be expected to decrease. If someone is identified with high certainty, then this indicates they may have distinctive features or higher gallery coverage. 
- Overall, margins give a simple per-probe confidence signal we use to adapt Top-N and improve overall coverage without touching the gallery.

# Robustness Analysis

The Table below provides a baseline for measuring whether or not the strategies for improving model robustness were efficient. 

![alt text](Images/image6.png)

(Table 6. Baseline uncertainty measures for comparison)


![alt text](Images/image7.png)
(Table 7. TTA and dynamic top-N confidences)

From the results, using TTA to change image orientation was not effective in improving the rate of identifying correctly first. There was also a slight decrease in the margin, meaning slightly higher uncertainty when handling identification this way. Stronger augmentations may help to increase robustness, but that was not shown from this test.

The results of the dynamic Top-N policy stated that if the margin was greater than or equal to 0.05 (confident), return Top-10, otherwise (uncertain), return Top-50.
Result: on 369 probes, this achieved 0.978 coverage , meaning the true identity is included 97.8% of the time.
By using this approach, the model keeps responses small for easy cases (Top-10), and automatically widens the list only when the ranking is uncertain. This raises recall compared to a fixed small N, without always paying the cost of returning 50 items, improving efficiency. 


