# Credit Default ML Report

## Preprocessing - David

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

## Conclusion + Evaluation - Kailen
- After finding that random forest was the best model from the validation set, I froze the model, and ran the final tests
- The results for the test set are as follows: 0.7711 ROC-AUC,  0.5198 Avg Precision, recall was about 60.2% meaning it caught 100 out of 166 defaults, and 45.5% precision meaning it made 121 false positives out of 584 non defaulters
- The ROC-AUC in the test

## Future Steps
- In the future might try to write some of the models from scratch or try different more complex models
- Might want to try to train the models without the pay_* feature and see what happens

## AI Disclosure
- Kailen: I used claude code to generate some code in the [data insights notebook](notebooks/data_insights.ipynb) but that notebook is only relevant for looking deeper into the dataset not the core pipeline. I also used claude code for function signatures and bug fixes in the [models.py](src/models.py) and the [models_and_interp](notebooks/models_and_interp.ipynb) files. No AI was used for the report.

- David: 