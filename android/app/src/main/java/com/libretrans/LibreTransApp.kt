package com.libretrans

import android.app.Application
import com.libretrans.engine.InterpreterCoordinator

class LibreTransApp : Application() {
    private val coordinatorLazy = lazy {
        InterpreterCoordinator(applicationContext)
    }
    val coordinator: InterpreterCoordinator by coordinatorLazy

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (coordinatorLazy.isInitialized()) {
            coordinator.onTrimMemory(level)
        }
    }

    override fun onTerminate() {
        if (coordinatorLazy.isInitialized()) {
            coordinator.close()
        }
        super.onTerminate()
    }
}
