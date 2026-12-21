cd /home/shiqk/sqk_file/MindSpeed-LLM/dataset

# for f in c4-train.*.bin; do
#   if [[ "$f" != *"_text_document.bin" ]]; then
#     echo mv "$f" "${f/.bin/_text_document.bin}"
#   fi
# done

# 给所有没有 _text_document 的 c4-train 文件名加上 _text_document
for f in c4-train.*.bin; do
  if [[ "$f" != *"_text_document.bin" ]]; then
    mv "$f" "${f/.bin/_text_document.bin}"
  fi
done

for f in c4-train.*.idx; do
  if [[ "$f" != *"_text_document.idx" ]]; then
    mv "$f" "${f/.idx/_text_document.idx}"
  fi
done
