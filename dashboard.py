from flask import Flask, render_template_string
from flask_socketio import SocketIO
import pandas as pd
import plotly.express as px
import threading
import time
import random
import json

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app, cors_allowed_origins="*")

df = pd.DataFrame(columns=['class'])
all_fruits = ['apple', 'banana', 'orange']  # fixed x-axis order

def get_plot_data(df):
    df_filtered = df[~df['class'].isin(['nothing', 'unknown'])]
    counts_df = df_filtered['class'].value_counts().reindex(all_fruits, fill_value=0).reset_index()
    counts_df.columns = ['Fruit', 'Count']

    bar_fig = px.bar(counts_df, x='Fruit', y='Count', title='Fruit Counts')
    fig_dict = bar_fig.to_dict()

    # Convert any numpy arrays to lists so it's JSON serializable
    return json.loads(json.dumps(fig_dict, default=lambda x: x.tolist() if hasattr(x, "tolist") else x))


HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Live Fruit Dashboard</title>
    <script src="https://cdn.socket.io/4.7.2/socket.io.min.js"></script>
    <script src="https://cdn.plot.ly/plotly-2.24.1.min.js"></script>
</head>
<body>
    <h1>Live Fruit Dashboard</h1>
    <div id="chart"></div>
    <script>
        const socket = io();

        // Initialize empty chart
        Plotly.newPlot('chart', [], {title: 'Fruit Counts'});
        socket.on('update_chart', function(data) {
            if(data.data && data.layout){
                Plotly.react('chart', data.data, data.layout);
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    plot_data = get_plot_data(df)
    return render_template_string(HTML, plot_data=plot_data)

# Function to emit chart updates
def update_chart():
    while True:
        time.sleep(0.5)  # update frequency
        plot_data = get_plot_data(df)
        socketio.emit('update_chart', plot_data)

# Simulate incoming data
def simulate_data():
    fruits = ['apple', 'banana', 'orange', 'nothing', 'unknown']
    global df
    while True:
        time.sleep(0.5)
        new_class = random.choice(fruits)
        df = pd.concat([df, pd.DataFrame([{'class': new_class}])], ignore_index=True)

if __name__ == '__main__':
    # Start background threads
    threading.Thread(target=simulate_data, daemon=True).start()
    threading.Thread(target=update_chart, daemon=True).start()

    # Run server accessible from local network
    socketio.run(app, host='0.0.0.0', port=5000, debug=True, allow_unsafe_werkzeug=True)
