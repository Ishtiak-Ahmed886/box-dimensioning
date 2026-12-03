package com.boxmeasure.ai.history

import android.content.Context
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Delete
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase
import kotlinx.coroutines.flow.Flow

@Entity(tableName = "scan_history")
data class ScanEntity(
    @androidx.room.PrimaryKey val id: String,
    val timestampMs: Long,
    val category: String,
    val classConfidence: Float,
    val lengthCm: Float,
    val widthCm: Float,
    val heightCm: Float,
    val volumeCm3: Float,
    val volumetricWeightKg: Float,
    val actualWeightKg: Float? = null,
    val billableWeightKg: Float? = null,
    val measurementMethod: String = "METHOD_A_ARCORE_MULTIVIEW",
    val qualityFlags: String = "{}",
    val uncertaintyCm: Float,
    val qualityAccepted: Boolean,
    val qualityReason: String,
    val framesUsed: Int,
    val metadataJson: String
)

@Dao
interface ScanDao {
    @Query("SELECT * FROM scan_history ORDER BY timestampMs DESC")
    fun observeAll(): Flow<List<ScanEntity>>

    @Query("SELECT * FROM scan_history WHERE id = :id LIMIT 1")
    suspend fun getById(id: String): ScanEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(scan: ScanEntity)

    @Delete
    suspend fun delete(scan: ScanEntity)
}

@Database(entities = [ScanEntity::class], version = 2, exportSchema = false)
abstract class BoxMeasureDatabase : RoomDatabase() {
    abstract fun scanDao(): ScanDao

    companion object {
        @Volatile
        private var INSTANCE: BoxMeasureDatabase? = null

        val MIGRATION_1_2 = object : Migration(1, 2) {
            override fun migrate(db: SupportSQLiteDatabase) {
                db.execSQL("ALTER TABLE scan_history ADD COLUMN actualWeightKg REAL")
                db.execSQL("ALTER TABLE scan_history ADD COLUMN billableWeightKg REAL")
                db.execSQL(
                    "ALTER TABLE scan_history ADD COLUMN measurementMethod TEXT NOT NULL DEFAULT 'METHOD_A_ARCORE_MULTIVIEW'"
                )
                db.execSQL(
                    "ALTER TABLE scan_history ADD COLUMN qualityFlags TEXT NOT NULL DEFAULT '{}'"
                )
            }
        }

        fun getInstance(context: Context): BoxMeasureDatabase {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    BoxMeasureDatabase::class.java,
                    "boxmeasure_offline.db"
                ).addMigrations(MIGRATION_1_2).build().also { INSTANCE = it }
            }
        }
    }
}
