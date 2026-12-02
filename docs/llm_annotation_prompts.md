# How the LLM labels were made

## Main label check on raw text

- Model: Claude Fable 5.2, used inside Excel.
- Sheet: `rawcheck_llm.xlsx` (not in git). A Rules tab with the three label rules in English and Nepali (the same rules the human readers get, in `docs/label_rules.md`) and a Label tab with only a row number and the tweet text (order seed 101). No dataset name, gold label or other reader's labels are in the sheet.
- Prompt, pasted as is:

> Read the Rules tab first, all of it. The tweets are not cleaned: they can contain @mentions and some English words, for example a reply that starts with "Rightly said". Ignore the mentions and the English words and decide from the Nepali text only; emojis, ! and ? still count. Then go to the Label tab and give each of the 100 tweets one label in column C: positive, negative or neutral, following the rules. Use only the text in this file. Do not open or look for any other file. Label each row on its own. Write a short note in column D only when you are unsure. Do not change any other cell. When you are done, save the file and tell me how many tweets you gave each label.

- Reply at the end of the task, in short: all 100 rows labelled in C2:C101 and the file saved; negative 52, neutral 22, positive 26. It wrote an "unsure" note on 17 rows, mostly mixed praise and criticism, possible sarcasm, or news that could be plain information; for one row (71) it said the Nepali meaning itself was unclear. It said it read the Rules tab in full, used only the file, changed nothing outside columns C and D, and checked that every label is one of the three allowed words.
- These counts and the 17 notes match the saved sheet (`rawcheck_llm.csv`).

## Pilot on cleaned text

The pilot (notebook 07, section 7) also used Claude Fable 5.2 in Excel as one of its two readers, on a different 100 tweets shown as cleaned text. Its rules were longer (four labels including unclear, with edge cases for news, announcements and appeals), and its exact prompt was not recorded. The pilot is reported only to show that cleaning removed cues the readers needed.
