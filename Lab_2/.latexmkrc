# Read by latexmk in every lab folder (terminal, VS Code, any computer).
# All generated files go to build/, which git ignores. Only the PDF is copied next to the .tex file.
$pdf_mode = 1;
$out_dir = 'build';
$aux_dir = 'build';
$success_cmd = "\"$^X\" -MFile::Copy -e \"copy(shift,shift) or die\" %D %R.pdf";
