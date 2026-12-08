# Credit Default ML Report

## Preprocessing - David
We checked the data for identical records and correctness of the binary target labels. Our data set contained 4997 records, we decided to split the data into 3,497 training records, 750 validation records, and 750 test records. We used a stratified 70/15/15 split to in order to have a consistent 22.1% default rate. Numeric features were median-imputed and standardized using the training mean and standard deviation. This is due to features such as credit limit and age have substantially different scales. Sex, education, and marriage were imputed using the most frequent category and one-hot encoded. Separate binary columns prevent the models from interpreting category codes as ordered amounts. We also kept undocumented codes and potentially meaningful negative repayment-status or bill values instead of removing them without evidence. In total, we produced 33 numeric feature columns from 23 raw inputs. The target label remained separate, and preprocessing settings were learned from training data and reused on validation and test data. During cross-validation, preprocessing belongs inside each training fold to prevent leakage.

## Models - Kailen
- I chose 4 different models based on what we did in class: Logistic regression, Random Forest, Decision Tree, and Histogram Gradient Boosting
- Next I ran 5-fold cross validation on the training data where histogram gradient boosting performed the best
- I then ran the models through a tuning step, with a set of different parameters for each one with RandomizedSearchCV
- After this I trained each model on the training data then evaluated their performances with the validation data set. After this step the random forest model ended up performing the best, and I chose that to be the final model.
- Lastly I ran some tests on the random forest model that I wil go over in the conclusion

## Interpretability - Kailen
- There are a few interesting things that I noticed when looking at the dataset.
- [Image in Cell 2: Correlation](notebooks/data_insights.ipynb)
- [Image in Cell 3: Permutation importance](notebooks/data_insights.ipynb)
- Both of these images show how much the pay_* features of the data have a very high correlation to defaulting especially pay_september. The thing is, is that the pay_* feature is measuring how late the payment was for each month. Pay_* ends up being a very easy thing to learn, because if someone is making their payments late every month it is much more likely they will default next month. 
- We didn't have time to try training the model without this feature, but it might be interesting to see if the model gets the same conclusions without the pay_* feature.

## Fairness - David
We used saved predictions from four models to see whether they made different kinds of mistakes across groups. The validation set included 750 customers. Of those, 166 defaulted and 584 did not. We used record IDs to match each prediction with the customer’s demographic information. The audit used only the validation set, and we kept all four models as they were. We compared groups by sex code, education code, marriage code, age range, and a combination of sex and age. We focused on two types of mistakes. A false positive happened when the model flagged a customer who did not default. A false negative happened when the model missed a customer who did default. At its original threshold of 0.5, the random forest missed 60 of the 166 defaults, giving it a false-negative rate of 36.1%. It also flagged 128 of the 584 customers who did not default, giving it a false-positive rate of 21.9%.
The missed-default rate varied across groups. Among the sex-by-age groups that met our sample size requirements, the model missed 17.9% of defaults for customers under 30 with sex code 2 and 44.8% for customers ages 30–39 with sex code 1. The gap was about 27 percentage points. To include a group in these comparisons, we required at least 30 customers, including at least 10 who defaulted and 10 who did not. We calculated 95% Wilson confidence intervals for each group’s error rates. Several intervals were wide and overlapped, so there was uncertainty about the size of the gaps. We also tested 1,330 combinations of models and thresholds across random forest and gradient boosting. Lowering the random forest threshold to 0.48 caught five more defaults, and instead it also incorrectly flagged 13 more customers. The largest error gap among eligible groups dropped from 27.0 to 26.6 percentage points. Based on these results, changing the threshold did not improve fairness.

## Conclusion + Evaluation - Kailen
- After finding that random forest was the best model from the validation set, I froze the model, and ran the final tests
- The results for the test set are as follows: 0.7711 ROC-AUC,  0.5198 Avg Precision, recall was about 60.2% meaning it caught 100 out of 166 defaults, and 45.5% precision meaning it made 121 false positives out of 584 non defaulters
- The ROC-AUC in the test of 0.7711 is nearly the same as the validation step of 0.771
- There are some false negatives (66 missed defaults): This comes from people who had paid their dues on time the last few months having a low risk for the model, so a sudden change in payments causes a miss
- And some false positives (121 false alarms): customers that had paid their dues late in the last few months and then started paying on time where sill flagged as defaulters


## Conclusion + Evaluation - David
The fairness analysis showed that evaluating overall performance alone is insufficient. A model can have useful default detection while making uneven errors across customer groups. Future work should focus on reducing group error-rate gaps while maintaining default detection. Potential experiments include comparing models with and without demographic features and checking group calibration and stability. Removing demographic inputs alone would not eliminate possible proxy effects. Because validation data supported repeated comparisons, these results remain exploratory.

## Future Steps
- In the future might try to write some of the models from scratch or try different more complex models
- Might want to try to train the models without the pay_* feature and see what happens

## AI Disclosure
- Kailen: I used claude code to generate some code in the [data insights notebook](notebooks/data_insights.ipynb) but that notebook is only relevant for looking deeper into the dataset not the core pipeline. I also used claude code for function signatures and bug fixes in the [models.py](src/models.py) and the [models_and_interp](notebooks/models_and_interp.ipynb) files. No AI was used for the report.
- David: I used ChatGPT/Codex to help understand and document preprocessing, generate a script to automate the preprocessing, generate and run fairness-audit and threshold-comparison code. AI did not retrain the models or perform the final test evaluation. AI was not used on this report.
