CREATE DATABASE IF NOT EXISTS people_counter;
USE people_counter;

CREATE TABLE IF NOT EXISTS people_log (
    id        INT AUTO_INCREMENT PRIMARY KEY,
    direction VARCHAR(3) NOT NULL,   -- IN or OUT
    count     INT        NOT NULL,   -- running total for that direction
    timestamp DATETIME   NOT NULL
);
