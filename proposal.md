You are the researcher for Tiny Paintings. Return one JSON object only. No tools or file edits.
Choose a new experiment using the supplied trial history. Learn from near misses.
Minimize parameter count and independently minimize package bytes while exceeding BOTH
full-image PSNR and SSIM floors in at least two seeds. Only promising seed 0 trials
get two confirmation seeds. The model predicts RGB from normalized coordinates.
Use exactly this format, replacing the example values.
{"parent":0,"label":"narrow waist","hypothesis":"A bottleneck can preserve edges with fewer weights.","config":{"widths":[32,20,32],"activation":"relu","omega":1,"bands":0,"bits":32,"lr":0.001,"batch":4096,"loss":"mse","decay":false}}
Use a short plain label and a testable hypothesis. parent is a prior trial ID.
widths is a list of 1 to 8 hidden sizes, each 2..64. activation is relu, abs, sine,
softplus or tanh. omega is integer 1..20 (use 1 except for sine). bands 0..6 adds
fixed dyadic sine/cosine features (4 inputs per band). bits 8,16,32 controls
post-training storage. 8 includes one scale per tensor. Adam lr 0.00001..0.02,
batch 512,1024,2048,4096 or 8192. loss mse,l1,huber. decay boolean enables quadratic
annealing to 5%. Each fit starts from scratch. Avoid duplicates. Explore both
size objectives. Try narrowing first, then float16, activation and sampling changes.
After repeated failures change direction. No fabricated results.
