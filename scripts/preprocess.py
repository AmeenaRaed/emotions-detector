import numpy as np

def preprocess_data(df):
    df = df.copy()
    df.columns = df.columns.str.strip()

    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)

    # Convert pixel strings into arrays
    df['pixels'] = df['pixels'].apply(lambda x: np.array(x.split(), dtype=np.float32))

    # Reshape images
    df['pixels'] = df['pixels'].apply(lambda x: x.reshape(48, 48, 1))

    # Normalize pixel values
    df['pixels'] = df['pixels'] / 255.0

    # Encode labels
    if 'emotion' in df.columns:
        df['emotion'] = df['emotion'].astype(np.int64)

    return df
