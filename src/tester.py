import analyzer

LEARNING_RATES = [ 0.005, 0.0025, 0.001, 0.0005, 0.00025, 0.0001 ]
EPOCH_COUNT = 20

for rate in LEARNING_RATES:
  print(f'Training\trate={rate}')
  analyzer.perform_analysis(EPOCH_COUNT, rate)
