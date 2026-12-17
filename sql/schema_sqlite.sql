CREATE TABLE market (id INTEGER PRIMARY KEY, symbol TEXT UNIQUE NOT NULL);
CREATE TABLE candle (
 market_id INTEGER NOT NULL REFERENCES market(id),
 ts BIGINT NOT NULL,
 open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
 volume REAL NOT NULL, quote_asset_volume REAL NOT NULL, number_of_trades INTEGER NOT NULL,
 taker_buy_base_asset_volume REAL NOT NULL, taker_buy_quote_asset_volume REAL NOT NULL,
 minutes INTEGER NOT NULL CHECK(minutes BETWEEN 1 AND 60),
 PRIMARY KEY(market_id,ts));
