import logging
from app import create_app
from app.predictor import load_models

logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s  %(levelname)-8s  %(name)s  —  %(message)s',
    datefmt='%H:%M:%S',
)
# Suppress noisy third-party debug logs
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('PIL').setLevel(logging.WARNING)
logging.getLogger('h5py').setLevel(logging.WARNING)
logging.getLogger('tensorflow').setLevel(logging.WARNING)

app = create_app()

if __name__ == '__main__':
    load_models()
    app.run(debug=True, host='0.0.0.0', port=5000)
