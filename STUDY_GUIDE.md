# Study guide: BDA lab (Scala + Apache Spark)

Original code is unchanged. Source: github.com/Bhargav12-surya/BDA-lab (the author's own lab work).
Use this to learn the concepts and write your own versions for your own lab.

## How to run (needs JDK 21 + Scala CLI)
    scala-cli run "Assignment 1/StudentPerformanceAnalysis.scala"
    scala-cli run "Assignment 2/SalesAnalysis.scala"
    scala-cli run "Assignment 3/DiabetesPrediction.scala"
Saved outputs are in each folder's `Spark output.txt` so you can compare.

---
## Assignment 1: RDDs (student performance)
Concepts: RDD creation, transformations vs actions, lazy evaluation, lineage.
- `sc.parallelize(records, 3)` splits a local list into 3 partitions.
- `filter`, `map`, `reduceByKey` are **transformations**: lazy, nothing runs yet.
- `collect()`, `mean()`, `max()` are **actions**: they trigger a job.
- The accumulator `checked` proves laziness: it prints 0 before `collect()` and 10 after.
- `reduceByKey(_ + _)` on (department, 1) pairs = count per department; it causes a shuffle.
- `toDebugString` prints the lineage (the DAG of RDD dependencies); a shuffle shows as a new stage.
Viva questions: Why is filter lazy? What is a narrow vs wide dependency? Why reduceByKey over groupByKey?

## Assignment 2: DataFrames (retail sales)
Concepts: schema, data cleaning, aggregation, Spark UI, DataFrame vs RDD, query plans.
- Reads every column as String first, so bad values can be shown as typed.
- `try_cast` returns null instead of failing; `when(...)` builds a text "issue" per row; rows with an issue are excluded.
- `total_sales = quantity_sold * unit_price`; then `groupBy(...).agg(sum(...))` for revenue by category/store.
- `explain("formatted")` shows the physical plan (HashAggregate, Exchange = shuffle, etc.).
- The job-group/statusTracker lines show `groupBy` alone runs no job; `collect()` does.
- The RDD version (`reduceByKey`) is computed too and compared with the DataFrame result.
Viva questions: DataFrame vs RDD? What does Catalyst do? What is an Exchange in the plan?

## Assignment 3: MLlib (diabetes prediction)
Concepts: ML pipeline, imputation, scaling, train/validation/test split, classification metrics.
- Zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI mean "missing" -> set to null -> median imputation.
  (Zero Pregnancies is valid, so it is kept.)
- Split is 60/20/20 using a hash of the features, so identical rows never land in different splits (avoids leakage).
- Pipeline = SQLTransformer (clean) -> Imputer -> VectorAssembler -> StandardScaler -> classifier.
  Imputer and scaler are fitted on training data only.
- Models: Logistic Regression, Decision Tree, Random Forest. Model chosen by validation F1, then reported on the test set.
- Metrics from the confusion matrix: accuracy=(TP+TN)/all, precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN).
Viva questions: Why scale features? Why fit the imputer on train only? Precision vs recall in medical screening?

## Good way to learn from this
1. Run each program and read the output next to the code.
2. Change one thing (threshold, depth, a new column) and predict the result before running.
3. Close the repo and rewrite each program from memory or from your own lab statement.
