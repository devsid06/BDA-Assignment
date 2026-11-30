//> using scala 2.13.18
//> using dep org.apache.spark::spark-sql:4.3.0
//> using jvm system
//> using javaOpt --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/java.lang.invoke=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED

package bdalab.assignment2

import java.nio.file.{Files, Paths}
import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

// From the repository root: scala-cli run "Assignment 2/SalesAnalysis.scala"
// To use another CSV or keep the Spark UI open, append: -- path/to/sales.csv --keep-ui
object SalesAnalysis {
  def main(args: Array[String]): Unit = {
    val csvPath = args.find(_ != "--keep-ui").getOrElse {
      if (Files.isRegularFile(Paths.get("sales.csv"))) "sales.csv" else "Assignment 2/sales.csv"
    }
    val sparkConf = new SparkConf().setAppName("Retail Sales Data Analysis - Spark SQL")
      .setIfMissing("spark.master", "local[2]")
      .setIfMissing("spark.sql.shuffle.partitions", "2")
    val spark = SparkSession.builder().config(sparkConf).getOrCreate()
    val sc = spark.sparkContext
    import spark.implicits._

    try {
      sc.setLogLevel("ERROR")

      // Define schema as strings first for validation
      val columnNames = Seq("transaction_id", "product_name", "category", "store_location",
        "quantity_sold", "unit_price", "transaction_date")
      val rawSchema = StructType(columnNames.map(StructField(_, StringType, nullable = true)))
      val rawDF = spark.read.schema(rawSchema).option("header", "true")
        .option("enforceSchema", "false").option("ignoreLeadingWhiteSpace", "true")
        .option("ignoreTrailingWhiteSpace", "true").csv(csvPath)

      println("\nFirst 5 rows from CSV")
      rawDF.show(5, truncate = false)

      // Parse numeric and date fields with try_cast for safe conversion
      val withParsed = rawDF
        .withColumn("parsed_qty", expr("try_cast(quantity_sold as int)"))
        .withColumn("parsed_price", expr("try_cast(unit_price as decimal(12,2))"))
        .withColumn("parsed_date", expr("try_cast(transaction_date as date)"))

      // Validate required fields and data quality
      val mandatoryFields = Seq("transaction_id", "product_name", "category", "store_location")
      val validationRules = mandatoryFields.map(f =>
        when(length(trim(coalesce(col(f), lit("")))) === 0, lit(s"$f is empty"))
      ) ++ Seq(
        when($"parsed_qty".isNull || $"parsed_qty" <= 0, "bad quantity"),
        when($"parsed_price".isNull || $"parsed_price" <= 0 || !$"unit_price".rlike("^[0-9]+([.][0-9]{1,2})?$"),
          "bad price format"),
        when($"parsed_date".isNull || !$"transaction_date".rlike("^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
          "bad date format")
      )
      val validated = withParsed.withColumn("errors", concat_ws("; ", validationRules: _*))

      println("\nInvalid or incomplete rows")
      validated.filter($"errors" =!= "").select((columnNames.map(col) :+ $"errors"): _*)
        .orderBy("transaction_id").show(100, truncate = false)

      // Keep only clean rows and compute total sales per transaction
      val cleanSales = validated.filter($"errors" === "").select(
        $"transaction_id", $"product_name", $"category", $"store_location",
        $"parsed_qty".as("quantity_sold"), $"parsed_price".as("unit_price"),
        $"parsed_date".as("transaction_date")
      ).withColumn("total_amount", $"quantity_sold" * $"unit_price")

      println("\nSchema of processed data")
      cleanSales.printSchema()
      val totalRows = rawDF.count()
      val cleanRows = cleanSales.count()
      println(s"Total rows: $totalRows | Clean rows: $cleanRows | Rejected: ${totalRows - cleanRows}")

      // Per-transaction sales amount
      println("\nPer-transaction sales (INR)")
      cleanSales.orderBy("transaction_id").show(100, truncate = false)

      // Overall revenue
      println("\nAggregate revenue (INR)")
      cleanSales.agg(sum("total_amount").as("total_revenue")).show(false)

      // Category-wise revenue analysis with job group tracking
      sc.setJobGroup("cat-rev", "Category revenue aggregation")
      val categoryRevenue = cleanSales.groupBy("category").agg(sum("total_amount").as("revenue"))
      val jobTracker = sc.statusTracker
      println(s"\nJobs in group before collect: ${jobTracker.getJobIdsForGroup("cat-rev").length}")
      val catResults = categoryRevenue.collect()
      println(s"Jobs in group after collect: ${jobTracker.getJobIdsForGroup("cat-rev").length}")
      sc.clearJobGroup()
      println("\nRevenue breakdown by category (INR)")
      println("Category                 Revenue")
      val catTotals = catResults.map(r => r.getString(0) -> BigDecimal(r.getDecimal(1)))
      catTotals.sortBy { case (cat, rev) => (-rev, cat) }.foreach {
        case (cat, rev) => println(f"$cat%-19s $rev%12.2f")
      }

      // Execution plan
      println("\nPhysical plan for category revenue query")
      categoryRevenue.explain("formatted")

      // Top 5 best-selling products by quantity
      println("\nTop 5 products by quantity sold")
      cleanSales.groupBy("product_name").agg(sum("quantity_sold").as("total_units"))
        .orderBy(desc("total_units"), asc("product_name")).limit(5).show(false)

      // Store-wise revenue comparison
      println("\nStore-wise revenue comparison (INR)")
      cleanSales.groupBy("store_location").agg(sum("total_amount").as("revenue"))
        .orderBy(desc("revenue"), asc("store_location")).show(false)

      // High-value transactions (above INR 10,000)
      println("\nHigh-value transactions (above INR 10,000)")
      cleanSales.filter($"total_amount" > 10000)
        .orderBy(desc("total_amount"), asc("transaction_id")).show(100, truncate = false)

      // Cross-verify category totals using RDD API
      println("\nCategory totals verified via RDD")
      val rddCatTotals = cleanSales.select("category", "total_amount").rdd
        .map(r => r.getString(0) -> BigDecimal(r.getDecimal(1)))
        .reduceByKey(_ + _)
      rddCatTotals.setName("Category revenue via reduceByKey")
      val rddResult = rddCatTotals.collect().sortBy(_._1)
      rddResult.foreach { case (cat, rev) => println(f"$cat%-19s $rev%12.2f") }
      println(s"RDD totals match DataFrame totals: ${rddResult.toMap == catTotals.toMap}")
      println(rddCatTotals.toDebugString)

      if (args.contains("--keep-ui")) {
        println(s"Spark UI: ${sc.uiWebUrl.getOrElse("disabled")}")
        println("Press Enter to stop.")
        scala.io.StdIn.readLine()
      }
    } finally {
      spark.stop()
    }
  }
}
