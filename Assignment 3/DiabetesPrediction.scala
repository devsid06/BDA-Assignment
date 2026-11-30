//> using scala 2.13.18
//> using dep org.apache.spark::spark-mllib:4.3.0
//> using jvm system
//> using javaOpt --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/java.lang.invoke=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED

package bdalab.assignment3

import java.nio.file.{Files, Paths}
import org.apache.spark.SparkConf
import org.apache.spark.ml.{Pipeline, PipelineStage}
import org.apache.spark.ml.classification.{DecisionTreeClassifier, LogisticRegression, RandomForestClassifier}
import org.apache.spark.ml.feature.{Imputer, SQLTransformer, StandardScaler, VectorAssembler}
import org.apache.spark.ml.functions.vector_to_array
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

// From the repository root: scala-cli run "Assignment 3/DiabetesPrediction.scala"
// Original CSV (a header was added to the local copy):
// https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
// Field definitions: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.names
object DiabetesPrediction {
  // The eight input feature columns from the Pima dataset
  val featureNames = Array("Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age")
  val afterClean = featureNames.map(_ + "_clean")
  val afterImpute = featureNames.map(_ + "_imputed")

  // Replace clinically impossible zeros (or negatives / NaN / Inf) with NULL.
  // Zero pregnancies is a valid value so it is kept.
  def buildCleaningStage(): SQLTransformer = {
    val exprs = featureNames.map { col =>
      val constraint = col match {
        case "Pregnancies" => s"$col >= 0 AND $col = floor($col)"
        case "Age"         => s"$col > 0 AND $col = floor($col)"
        case "DiabetesPedigreeFunction" => s"$col >= 0"
        case _             => s"$col > 0"
      }
      s"CASE WHEN $constraint AND abs($col) < double('Infinity') " +
        s"THEN $col ELSE CAST(NULL AS DOUBLE) END AS ${col}_clean"
    }
    new SQLTransformer().setStatement("SELECT *, " + exprs.mkString(", ") + " FROM __THIS__")
  }

  // Confusion matrix container with derived metrics
  case class ConfusionMatrix(tp: Long, tn: Long, fp: Long, fn: Long) {
    private def safeDivide(num: Long, den: Long): Double = if (den == 0) 0.0 else num.toDouble / den
    def accuracy: Double  = safeDivide(tp + tn, tp + tn + fp + fn)
    def precision: Double = safeDivide(tp, tp + fp)
    def recall: Double    = safeDivide(tp, tp + fn)
    def f1Score: Double   = safeDivide(2 * tp, 2 * tp + fp + fn)
  }

  def computeMetrics(predictionDF: DataFrame): ConfusionMatrix = {
    val cells = predictionDF.groupBy("Outcome", "prediction").count().collect().map { row =>
      (row.getDouble(0), row.getDouble(1)) -> row.getLong(2)
    }.toMap.withDefaultValue(0L)
    ConfusionMatrix(cells((1, 1)), cells((0, 0)), cells((0, 1)), cells((1, 0)))
  }

  def displayMetrics(title: String, results: Seq[(String, ConfusionMatrix)]): Unit = {
    println("\n" + title + " (positive = diabetic, class 1)")
    println("Model                  Accuracy  Precision  Recall     F1    TP   TN   FP   FN")
    results.foreach { case (label, m) =>
      println(f"$label%-21s  ${m.accuracy}%8.4f  ${m.precision}%9.4f  ${m.recall}%6.4f  ${m.f1Score}%6.4f  ${m.tp}%3d  ${m.tn}%3d  ${m.fp}%3d  ${m.fn}%3d")
    }
  }

  def main(args: Array[String]): Unit = {
    val dataFile = args.headOption.getOrElse {
      if (Files.isRegularFile(Paths.get("diabetes.csv"))) "diabetes.csv" else "Assignment 3/diabetes.csv"
    }
    val sparkConf = new SparkConf().setAppName("Diabetes Risk Prediction - Spark MLlib")
      .setIfMissing("spark.master", "local[2]").setIfMissing("spark.sql.shuffle.partitions", "2")
    val spark = SparkSession.builder().config(sparkConf).getOrCreate()
    import spark.implicits._
    try {
      spark.sparkContext.setLogLevel("ERROR")

      // Load dataset with explicit schema
      val dataSchema = StructType((featureNames :+ "Outcome").map(StructField(_, DoubleType, nullable = true)))
      val rawData = spark.read.option("header", "true").option("enforceSchema", "false").schema(dataSchema).csv(dataFile)
      val validData = rawData.filter($"Outcome".isin(0.0, 1.0))
      val rawCount = rawData.count()
      println(s"Loaded $rawCount records. Dropped ${rawCount - validData.count()} with invalid outcome.")
      println("Features: " + featureNames.mkString(", ") + ". Label: Outcome (0=no diabetes, 1=diabetes).")

      // Audit missing values before imputation
      val auditDF = buildCleaningStage().transform(validData)
      val missingCounts = featureNames.map(f => count(when(col(f + "_clean").isNull, 1)).as(f))
      println("\nMissing/invalid values per feature (before median imputation)")
      auditDF.agg(missingCounts.head, missingCounts.tail.toIndexedSeq: _*).show(false)

      // Deterministic 60/20/20 split using hash of features
      val hashBucket = pmod(xxhash64(featureNames.toIndexedSeq.map(col): _*), lit(100))
      val splitData = validData.withColumn("partition", when(hashBucket < 60, "train")
        .when(hashBucket < 80, "val").otherwise("test")).cache()
      println("Data split sizes and class balance (target: 60/20/20)")
      splitData.groupBy("partition").agg(count(lit(1)).as("total"),
        count(when($"Outcome" === 0, 1)).as("class_0"), count(when($"Outcome" === 1, 1)).as("class_1"))
        .orderBy("partition").show(false)
      val trainSet = splitData.filter($"partition" === "train")
      val valSet   = splitData.filter($"partition" === "val")
      val testSet  = splitData.filter($"partition" === "test")

      // Build pipeline: clean → impute → assemble → scale → classify
      println("Pipeline: SQLTransformer (clean zeros) → Median Imputer → VectorAssembler → StandardScaler → Classifier")
      println("Imputer and scaler are fitted only on the training partition.")
      val medianImputer = new Imputer().setInputCols(afterClean).setOutputCols(afterImpute).setStrategy("median")
      val vecAssembler = new VectorAssembler().setInputCols(afterImpute).setOutputCol("rawFeatures")
      val featureScaler = new StandardScaler().setInputCol("rawFeatures").setOutputCol("features")
        .setWithMean(true).setWithStd(true)

      val algorithms: Seq[(String, PipelineStage)] = Seq(
        "Logistic regression" -> new LogisticRegression().setLabelCol("Outcome").setMaxIter(100).setRegParam(0.01),
        "Decision tree"       -> new DecisionTreeClassifier().setLabelCol("Outcome").setMaxDepth(4).setSeed(42L),
        "Random forest"       -> new RandomForestClassifier().setLabelCol("Outcome").setNumTrees(60).setMaxDepth(5).setSeed(42L)
      )
      val trainedModels = algorithms.map { case (name, algo) =>
        val pipelineStages = Array[PipelineStage](buildCleaningStage(), medianImputer, vecAssembler, featureScaler, algo)
        name -> new Pipeline().setStages(pipelineStages).fit(trainSet)
      }

      // Evaluate on validation set and pick the best by F1 (recall as tiebreaker)
      val valMetrics = trainedModels.map { case (name, model) => name -> computeMetrics(model.transform(valSet)) }
      displayMetrics("Validation set comparison", valMetrics)
      val (selectedName, selectedValScore) = valMetrics.maxBy { case (_, m) => (m.f1Score, m.recall) }
      println(f"Best model: $selectedName (validation F1 = ${selectedValScore.f1Score}%.4f, recall as tiebreaker).")

      // Final evaluation on held-out test set
      val testMetrics = trainedModels.map { case (name, model) => name -> computeMetrics(model.transform(testSet)) }
      displayMetrics("Test set evaluation (held-out)", testMetrics)
      val bestOnTest = testMetrics.maxBy { case (_, m) => (m.f1Score, m.recall) }._1
      println(s"Best test F1: $bestOnTest.")
      val ts = testMetrics.toMap.apply(selectedName)
      println(s"$selectedName correctly identified ${ts.tp} of ${ts.tp + ts.fn} diabetic records " +
        s"and misclassified ${ts.fp} of ${ts.tn + ts.fp} non-diabetic records as diabetic.")

      // Score fictional patient examples
      val samplePatients = Seq(
        ("Patient X", 1.0, 88.0, 66.0, 22.0, 70.0, 23.5, 0.25, 25.0),
        ("Patient Y", 6.0, 174.0, 86.0, 36.0, 150.0, 38.2, 0.70, 51.0),
        ("Patient Z", 2.0, 124.0, 74.0, 28.0, 0.0, 30.1, 0.44, 34.0)
      ).toDF((Array("patient_id") ++ featureNames).toIndexedSeq: _*)
      val chosenModel = trainedModels.toMap.apply(selectedName)
      println(s"\nScoring sample patients with $selectedName (Patient Z has missing insulin)")
      chosenModel.transform(samplePatients)
        .withColumn("diabetes_probability", round(vector_to_array($"probability")(1), 4))
        .withColumn("predicted_label", when($"prediction" === 1, "diabetic").otherwise("non-diabetic"))
        .select((Array("patient_id") ++ featureNames ++ Array("diabetes_probability", "predicted_label")).toIndexedSeq.map(col): _*)
        .orderBy("patient_id").show(false)
      println("The probability column reflects the model's confidence for class 1 (diabetic). " +
        "The original dataset covers adult women of Pima heritage, so these results are specific to that population.")

      println("\nSpark execution model")
      println("Spark distributes work across partitions. Logistic regression aggregates gradients from each partition. " +
        "Tree-based models aggregate split statistics. The driver coordinates training stages while executors " +
        "process partitions in parallel for both training and scoring.")
      println(s"Spark master: ${spark.sparkContext.master}")
      splitData.unpersist()
    } finally spark.stop()
  }
}
