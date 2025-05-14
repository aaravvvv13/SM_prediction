# import streamlit as st
# import numpy as np
# import pandas as pd
# import yfinance as yf
# from sklearn.preprocessing import MinMaxScaler
# from keras.models import Sequential
# from keras.layers import LSTM, Dropout, Dense
# import matplotlib.pyplot as plt
# from datetime import datetime

# # Set page config
# st.set_page_config(page_title="Stock Predictor with EMA + LSTM", layout="wide")

# # App title
# st.title("📈 Stock Price Prediction using 9 & 15 EMA + LSTM")

# # User Inputs
# stock = st.text_input("Enter Stock Symbol (e.g. AAPL, RELIANCE.NS, BTC-USD)", value="AAPL")
# start_date = st.date_input("Select Start Date", value=datetime(2000, 1, 1))
# end_date = st.date_input("Select End Date", value=datetime(2025, 1, 31))

# # Load stock data
# st.write(f"🔄 Downloading data for {stock}...")
# try:
#     data = yf.download(stock, start=start_date, end=end_date)
#     data.reset_index(inplace=True)

#     # Plot 9 EMA and 15 EMA
#     ma_9 = data['Close'].rolling(9).mean()
#     ma_15 = data['Close'].rolling(15).mean()

#     st.subheader("📊 Price vs 9-EMA vs 15-EMA")
#     fig, ax = plt.subplots(figsize=(10, 5))
#     ax.plot(data['Close'], label="Close Price", color='green')
#     ax.plot(ma_9, label="9 EMA", color='red')
#     ax.plot(ma_15, label="15 EMA", color='blue')
#     ax.legend()
#     st.pyplot(fig)

#     # Preprocessing
#     data.dropna(inplace=True)
#     data_train = pd.DataFrame(data['Close'][0:int(len(data)*0.80)])
#     data_test = pd.DataFrame(data['Close'][int(len(data)*0.80):])

#     scaler = MinMaxScaler(feature_range=(0, 1))
#     data_train_scaled = scaler.fit_transform(data_train)

#     x_train, y_train = [], []
#     for i in range(100, data_train_scaled.shape[0]):
#         x_train.append(data_train_scaled[i-100:i])
#         y_train.append(data_train_scaled[i, 0])

#     x_train, y_train = np.array(x_train), np.array(y_train)
#     x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))

#     # Model
#     st.subheader("🧠 Training LSTM model...")
#     model = Sequential()
#     model.add(LSTM(50, activation='relu', return_sequences=True, input_shape=(x_train.shape[1], 1)))
#     model.add(Dropout(0.2))
#     model.add(LSTM(60, activation='relu', return_sequences=True))
#     model.add(Dropout(0.3))
#     model.add(LSTM(80, activation='relu', return_sequences=True))
#     model.add(Dropout(0.4))
#     model.add(LSTM(120, activation='relu'))
#     model.add(Dropout(0.5))
#     model.add(Dense(1))
#     model.compile(optimizer='adam', loss='mean_squared_error')

#     model.fit(x_train, y_train, epochs=5, batch_size=32, verbose=1)
#     st.success("✅ Model trained successfully!")

#     # Testing
#     past_100 = data_train.tail(100)
#     final_df = pd.concat([past_100, data_test], ignore_index=True)
#     final_scaled = scaler.transform(final_df)

#     x_test, y_test = [], []
#     for i in range(100, final_scaled.shape[0]):
#         x_test.append(final_scaled[i-100:i])
#         y_test.append(final_scaled[i, 0])

#     x_test = np.array(x_test)
#     y_test = np.array(y_test)
#     y_pred = model.predict(x_test)

#     # Inverse scaling
#     scale = 1 / scaler.scale_[0]
#     y_pred = y_pred * scale
#     y_test = y_test * scale

#     # Plot prediction vs actual
#     st.subheader("🔮 Actual vs Predicted Price")
#     fig2, ax2 = plt.subplots(figsize=(10, 5))
#     ax2.plot(y_test, color='green', label="Actual Price")
#     ax2.plot(y_pred, color='red', label="Predicted Price")
#     ax2.set_xlabel("Time")
#     ax2.set_ylabel("Price")
#     ax2.legend()
#     st.pyplot(fig2)

#     st.caption("📍 Built using Streamlit, yFinance, and LSTM")

# except Exception as e:
#     st.error(f"❌ Error loading data or training model: {e}")



# import streamlit as st
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import yfinance as yf
# from sklearn.preprocessing import MinMaxScaler
# from keras.models import Sequential
# from keras.layers import LSTM, Dense, Dropout

# st.title("📈 Gold Futures (GC=F) Price Prediction with 9 & 15 EMA")

# # Input section
# stock = st.text_input("Enter Stock Symbol (e.g. GC=F, ^NSEI):", value="GC=F")
# start_date = st.date_input("Start Date", value=pd.to_datetime("2000-01-01"))
# end_date = st.date_input("End Date", value=pd.to_datetime("2025-01-31"))

# if stock and start_date and end_date:
#     data = yf.download(stock, start=start_date, end=end_date)

#     if isinstance(data.columns, pd.MultiIndex):
#         if 'Close' in data.columns.levels[0]:
#             data = data['Close'].copy()
#             data = pd.DataFrame(data)
#             data.columns = ['Close']
#         else:
#             st.error("Couldn't find 'Close' prices in downloaded data.")
#             st.stop()

#     data.reset_index(inplace=True)

#     # Compute EMAs
#     data['9-EMA'] = data['Close'].rolling(window=9).mean()
#     data['15-EMA'] = data['Close'].rolling(window=15).mean()

#     st.subheader(f"{stock} Price with 9-EMA and 15-EMA")
#     st.line_chart(data[['Close', '9-EMA', '15-EMA']].dropna())

#     # Prepare Data for LSTM
#     data.dropna(inplace=True)
#     data_train = pd.DataFrame(data['Close'][0:int(len(data)*0.80)])
#     data_test = pd.DataFrame(data['Close'][int(len(data)*0.80):])

#     scaler = MinMaxScaler(feature_range=(0,1))
#     data_train_scaled = scaler.fit_transform(data_train)

#     x_train, y_train = [], []
#     for i in range(100, len(data_train_scaled)):
#         x_train.append(data_train_scaled[i-100:i])
#         y_train.append(data_train_scaled[i, 0])

#     x_train, y_train = np.array(x_train), np.array(y_train)
#     x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

#     # Model Definition
#     model = Sequential()
#     model.add(LSTM(units=50, activation='relu', return_sequences=True, input_shape=(x_train.shape[1], 1)))
#     model.add(Dropout(0.2))
#     model.add(LSTM(units=60, activation='relu', return_sequences=True))
#     model.add(Dropout(0.3))
#     model.add(LSTM(units=80, activation='relu', return_sequences=True))
#     model.add(Dropout(0.4))
#     model.add(LSTM(units=120, activation='relu'))
#     model.add(Dropout(0.5))
#     model.add(Dense(units=1))

#     model.compile(optimizer='adam', loss='mean_squared_error')
#     model.fit(x_train, y_train, epochs=50, batch_size=32, verbose=0)

#     # Prepare test data
#     past_100 = data_train.tail(100)
#     final_df = pd.concat([past_100, data_test], ignore_index=True)
#     input_data = scaler.transform(final_df)

#     x_test, y_test = [], []
#     for i in range(100, input_data.shape[0]):
#         x_test.append(input_data[i-100:i])
#         y_test.append(input_data[i, 0])

#     x_test, y_test = np.array(x_test), np.array(y_test)

#     y_predicted = model.predict(x_test)
#     scale_factor = 1 / scaler.scale_[0]
#     y_predicted = y_predicted * scale_factor
#     y_test = y_test * scale_factor

#     # Plot Predictions
#     st.subheader("📊 Predicted vs Actual Prices")
#     fig2 = plt.figure(figsize=(10, 6))
#     plt.plot(y_test, label='Actual Price', color='g')
#     plt.plot(y_predicted, label='Predicted Price', color='r')
#     plt.xlabel('Time')
#     plt.ylabel('Price')
#     plt.legend()
#     st.pyplot(fig2)

#     st.success("✅ Prediction Complete! You can adjust the stock symbol or date range above.")



# import streamlit as st
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import yfinance as yf
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
# from keras.models import Sequential
# from keras.layers import LSTM, Dense, Dropout
# import math

# st.title("📈 Gold Futures (GC=F) Price Prediction with 9 & 15 EMA")

# # Input section
# stock = st.text_input("Enter Stock Symbol (e.g. GC=F, ^NSEI):", value="GC=F")
# start_date = st.date_input("Start Date", value=pd.to_datetime("2000-01-01"))
# end_date = st.date_input("End Date", value=pd.to_datetime("2025-01-31"))

# if stock and start_date and end_date:
#     data = yf.download(stock, start=start_date, end=end_date)

#     if isinstance(data.columns, pd.MultiIndex):
#         if 'Close' in data.columns.levels[0]:
#             data = data['Close'].copy()
#             data = pd.DataFrame(data)
#             data.columns = ['Close']
#         else:
#             st.error("Couldn't find 'Close' prices in downloaded data.")
#             st.stop()

#     data.reset_index(inplace=True)

#     # Compute EMAs
#     data['9-EMA'] = data['Close'].rolling(window=9).mean()
#     data['15-EMA'] = data['Close'].rolling(window=15).mean()

#     st.subheader(f"{stock} Price with 9-EMA and 15-EMA")
#     st.line_chart(data[['Close', '9-EMA', '15-EMA']].dropna())

#     # Prepare Data for LSTM
#     data.dropna(inplace=True)
#     data_train = pd.DataFrame(data['Close'][0:int(len(data)*0.80)])
#     data_test = pd.DataFrame(data['Close'][int(len(data)*0.80):])

#     scaler = MinMaxScaler(feature_range=(0,1))
#     data_train_scaled = scaler.fit_transform(data_train)

#     x_train, y_train = [], []
#     for i in range(100, len(data_train_scaled)):
#         x_train.append(data_train_scaled[i-100:i])
#         y_train.append(data_train_scaled[i, 0])

#     x_train, y_train = np.array(x_train), np.array(y_train)
#     x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

#     # Model Definition
#     model = Sequential()
#     model.add(LSTM(units=50, activation='relu', return_sequences=True, input_shape=(x_train.shape[1], 1)))
#     model.add(Dropout(0.2))
#     model.add(LSTM(units=60, activation='relu', return_sequences=True))
#     model.add(Dropout(0.3))
#     model.add(LSTM(units=80, activation='relu', return_sequences=True))
#     model.add(Dropout(0.4))
#     model.add(LSTM(units=120, activation='relu'))
#     model.add(Dropout(0.5))
#     model.add(Dense(units=1))

#     model.compile(optimizer='adam', loss='mean_squared_error')
#     model.fit(x_train, y_train, epochs=50, batch_size=32, verbose=0)

#     # Prepare test data
#     past_100 = data_train.tail(100)
#     final_df = pd.concat([past_100, data_test], ignore_index=True)
#     input_data = scaler.transform(final_df)

#     x_test, y_test = [], []
#     for i in range(100, input_data.shape[0]):
#         x_test.append(input_data[i-100:i])
#         y_test.append(input_data[i, 0])

#     x_test, y_test = np.array(x_test), np.array(y_test)

#     y_predicted = model.predict(x_test)
#     scale_factor = 1 / scaler.scale_[0]
#     y_predicted = y_predicted * scale_factor
#     y_test = y_test * scale_factor

#     # Metrics Calculation
#     rmse = math.sqrt(mean_squared_error(y_test, y_predicted))
#     mae = mean_absolute_error(y_test, y_predicted)
#     r2 = r2_score(y_test, y_predicted)

#     st.markdown("### 📉 Model Evaluation Metrics")
#     st.write(f"- Root Mean Squared Error (RMSE): {rmse:.2f}")
#     st.write(f"- Mean Absolute Error (MAE): {mae:.2f}")
#     st.write(f"- R² Score: {r2:.2f}")

#     # Plot Predictions
#     st.subheader("📊 Predicted vs Actual Prices")
#     fig2 = plt.figure(figsize=(10, 6))
#     plt.plot(y_test, label='Actual Price', color='g')
#     plt.plot(y_predicted, label='Predicted Price', color='r')
#     plt.xlabel('Time')
#     plt.ylabel('Price')
#     plt.legend()
#     st.pyplot(fig2)

#     st.success("✅ Prediction Complete! You can adjust the stock symbol or date range above.")


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from keras.models import load_model
# from tensorflow.keras.models import load_model
import joblib
import math

st.title("📈 Price Prediction with 9 & 15 EMA")

# Input section
stock = st.text_input("Enter Stock Symbol (e.g. GC=F, ^NSEI):", value="GC=F")
start_date = st.date_input("Start Date", value=pd.to_datetime("2000-01-01"))
end_date = st.date_input("End Date", value=pd.to_datetime("2025-01-31"))

if stock and start_date and end_date:
    data = yf.download(stock, start=start_date, end=end_date)

    if isinstance(data.columns, pd.MultiIndex):
        if 'Close' in data.columns.levels[0]:
            data = data['Close'].copy()
            data = pd.DataFrame(data)
            data.columns = ['Close']
        else:
            st.error("Couldn't find 'Close' prices in downloaded data.")
            st.stop()

    data.reset_index(inplace=True)

    # Compute EMAs
    data['9-EMA'] = data['Close'].rolling(window=9).mean()
    data['15-EMA'] = data['Close'].rolling(window=15).mean()

    st.subheader(f"{stock} Price with 9-EMA and 15-EMA")
    st.line_chart(data[['Close', '9-EMA', '15-EMA']].dropna())

    # Prepare Data for Prediction using Saved Model
    data.dropna(inplace=True)
    data_train = pd.DataFrame(data['Close'][0:int(len(data)*0.80)])
    data_test = pd.DataFrame(data['Close'][int(len(data)*0.80):])

    if data_train.empty or len(data_train) < 101:
        st.warning("Not enough data to process. Try selecting a wider date range.")
        st.stop()

    # Load saved model and scaler
    try:
        model = load_model("stock_price_model.h5")
        scaler = joblib.load("gold_scaler.save")
        y_test = np.load("y_test.npy")
        y_predicted = np.load("y_pred.npy")
    except Exception as e:
        st.error(f"Error loading model or data: {e}")
        st.stop()

    # Metrics Calculation
    rmse = math.sqrt(mean_squared_error(y_test, y_predicted))
    mae = mean_absolute_error(y_test, y_predicted)
    r2 = r2_score(y_test, y_predicted)

    st.markdown("### 📉 Model Evaluation Metrics")
    # st.write(f"- Root Mean Squared Error (RMSE): {rmse:.2f}")
    # st.write(f"- Mean Absolute Error (MAE): {mae:.2f}")
    st.write(f"- R² Score: {r2:.2f}")

    # Plot Predictions
    st.subheader("📊 Predicted vs Actual Prices")
    fig2 = plt.figure(figsize=(10, 6))
    plt.plot(y_test, label='Actual Price', color='g')
    plt.plot(y_predicted, label='Predicted Price', color='r')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    st.pyplot(fig2)

    st.success("✅ Prediction Complete! You can adjust the stock symbol or date range above.")
