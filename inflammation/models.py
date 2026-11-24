"""Module containing models representing patients and their data.

The Model layer is responsible for the 'business logic' part of the software.

Patients' data is held in an inflammation table (2D array) where each row contains
inflammation data for a single patient taken over a number of days
and each column represents a single day across all patients.
"""

import numpy as np


def load_csv(filename: str) -> np.ndarray:
    """Load a Numpy array from a CSV
    
    Parameters:
    -----------
    filename: str
        path to the csv file
        
    Returns
    -------
    np.ndarray
        2D array of inflammation data
    """
    return np.loadtxt(fname=filename, delimiter=',')


def daily_mean(data):
    """Calculate the daily mean of a 2D inflammation data array.

    :param data: 2D data array
    :returns: Array with mean values of each column in data
    """
    return np.mean(data, axis=0)


def daily_max(data):
    """Calculate the daily max of a 2D inflammation data array.

    :param data: 2D data array
    :returns: Array with max values of each row in data
    """
    return np.max(data, axis=0)


def daily_min(data):
    """Calculate the daily min of a 2D inflammation data array.

    :param data: 2D data array
    :returns: Array with min values of each row in data
    """
    return np.min(data, axis=0)


def standard_deviation(data):
    """Computes and returns standard deviation for data."""
    mean_value = np.mean(data, axis=0)
    devs = []
    for entry in data:
        devs.append(np.square(entry - mean_value))

    s_dev2 = sum(devs) / len(data)
    return {'standard deviation': s_dev2}
