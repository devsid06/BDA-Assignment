//> using scala 2.13.18
//> using dep org.apache.spark::spark-core:4.3.0
//> using jvm system
//> using javaOpt --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/java.lang.invoke=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED

package bdalab.assignment1

import org.apache.spark.{SparkConf, SparkContext}

// From the repository root: scala-cli run "Assignment 1/StudentPerformanceAnalysis.scala"

case class StudentRecord(
    rollNo: Int,
    fullName: String,
    branch: String,
    sem: Int,
    score: Double
)

object StudentPerformanceAnalysis {
  def main(args: Array[String]): Unit = {
    val sparkConf = new SparkConf()
      .setAppName("Academic Performance Evaluation - Spark RDD")
      .setIfMissing("spark.master", "local[2]")
    val ctx = new SparkContext(sparkConf)
    try {
      ctx.setLogLevel("ERROR")

      // Hardcoded student data for analysis
      val data = List(
        StudentRecord(201, "Arjun Mehta", "CSE", 6, 82.0),
        StudentRecord(202, "Kavya Reddy", "AI & DS", 6, 91.5),
        StudentRecord(203, "Rahul Joshi", "ECE", 6, 67.0),
        StudentRecord(204, "Nisha Kulkarni", "CSE", 6, 78.5),
        StudentRecord(205, "Aditya Rao", "AI & DS", 6, 95.0),
        StudentRecord(206, "Swathi Bhat", "ECE", 6, 73.0),
        StudentRecord(207, "Manish Tiwari", "CSE", 6, 86.5),
        StudentRecord(208, "Pooja Saxena", "AI & DS", 6, 69.5),
        StudentRecord(209, "Siddharth Das", "ECE", 6, 88.0),
        StudentRecord(210, "Riya Chopra", "AI & DS", 6, 77.0)
      )
      val studentRDD = ctx.parallelize(data, 2)

      // Display all student records
      println("Roll  Name              Branch      Sem   Score")
      studentRDD.collect().foreach { r =>
        println(f"${r.rollNo}%-5d ${r.fullName}%-17s ${r.branch}%-11s ${r.sem}%3d ${r.score}%7.1f")
      }

      // Filter students scoring above 80 using an accumulator to track evaluation count
      val evaluationCounter = ctx.longAccumulator("Evaluation counter")
      val topPerformers = studentRDD.filter { r =>
        evaluationCounter.add(1)
        r.score > 80
      }.map(_.fullName)

      println(s"\nEvaluation counter before action: ${evaluationCounter.value}")
      val topNames = topPerformers.collect()
      println(s"Evaluation counter after action: ${evaluationCounter.value}")
      println(s"Students scoring above 80 (${topNames.length}): ${topNames.mkString(", ")}")

      // Branch-wise student count
      val branchDistribution = studentRDD.map(r => (r.branch, 1)).reduceByKey(_ + _)
      println("\nBranch-wise student distribution")
      branchDistribution.collect().sortBy(_._1).foreach { case (branch, total) =>
        println(s"  $branch -> $total students")
      }

      // Aggregate statistics
      val avgScore = studentRDD.map(_.score).mean()
      val topper = studentRDD.max()(Ordering.by[StudentRecord, Double](_.score))
      val lowest = studentRDD.min()(Ordering.by[StudentRecord, Double](_.score))
      println(f"\nClass average score: $avgScore%.2f")
      println(f"Topper: ${topper.fullName} (Roll ${topper.rollNo}, ${topper.branch}) - ${topper.score}%.1f")
      println(f"Lowest: ${lowest.fullName} (Roll ${lowest.rollNo}, ${lowest.branch}) - ${lowest.score}%.1f")

      // RDD lineage
      println("\nRDD lineage for top performers filter")
      println(topPerformers.toDebugString)
      println("\nRDD lineage for branch distribution")
      println(branchDistribution.toDebugString)
    } finally {
      ctx.stop()
    }
  }
}
