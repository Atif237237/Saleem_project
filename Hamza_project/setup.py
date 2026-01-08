from setuptools import setup, find_packages

setup(
    name="hazmat_suite",
    version="1.0.0",
    description="A library for Gas Dispersion, Leakage and Energy Flux Modeling",
    author="Your Name",  # Apna naam likhein
    packages=find_packages(),
    
    # Ye line zaroori hai taake db.sqlite3 file package ke sath jaye
    include_package_data=True,
    
    install_requires=[
        'numpy',
        'matplotlib',
        'scipy',
    ],
    
    # Python version requirement
    python_requires='>=3.6',
)  