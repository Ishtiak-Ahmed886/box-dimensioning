package com.boxmeasure.ai

import android.app.Activity
import android.app.Instrumentation
import android.content.Context
import android.os.Bundle
import org.junit.runner.JUnitCore

class BoxMeasureDeviceRunner : Instrumentation() {

    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        appContext = targetContext
        instrContext = context
        start()
    }

    override fun onStart() {
        super.onStart()
        val result = JUnitCore.runClasses(DeviceRuntimeInstrumentationTest::class.java)
        val sb = StringBuilder()
        sb.append("Device tests run=").append(result.runCount)
            .append(" failures=").append(result.failureCount)
            .append(" ignored=").append(result.ignoreCount)
            .append(" timeMs=").append(result.runTime)
            .append("\n")
        for (detail in extraLogs) {
            sb.append("  ").append(detail).append("\n")
        }
        for (fail in result.failures) {
            sb.append("FAIL: ").append(fail.testHeader).append(" -> ").append(fail.message).append("\n")
            sb.append(fail.trace).append("\n")
        }
        val bundle = Bundle().apply {
            putString(REPORT_KEY_STREAM, "\n$sb")
            putInt("run_count", result.runCount)
            putInt("failure_count", result.failureCount)
        }
        val code = if (result.wasSuccessful()) Activity.RESULT_OK else Activity.RESULT_CANCELED
        finish(code, bundle)
    }

    companion object {
        private const val REPORT_KEY_STREAM = "stream"
        lateinit var appContext: Context
        lateinit var instrContext: Context
        val extraLogs: MutableList<String> = mutableListOf()
    }
}
