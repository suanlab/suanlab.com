import assert from 'node:assert/strict';
import { test } from 'node:test';
import { promptBuilders, promptSnippets, promptWorkflows } from '../src/data/prompts';
import { defaultPromptValues, detectPromptVariables, substitutePromptVariables } from '../src/lib/prompt-state';
import { prefillBuilder } from '../src/components/prompts/helpers';

for (const lang of ['ko', 'en'] as const) {
  test(`all builders preserve field values and output language (${lang})`, () => {
    for (const builder of promptBuilders) {
      const values = defaultPromptValues(builder.fields, lang);
      for (const field of builder.fields) {
        if (field.type === 'multiselect') values[field.id] = field.options!.map(o => o.value);
        if (field.type === 'text' || field.type === 'textarea') values[field.id] = 'sample-' + field.id + '\nline-two';
      }
      const text = builder.generate(values, lang);
      assert.ok(text.includes(builder.title[lang]), builder.id);
      assert.doesNotMatch(text, /^(?:undefined|null)$|\[object Object\]|\bNaN\b/m, builder.id);
      if (lang === 'en') assert.doesNotMatch(text, /[가-힣]/, builder.id);
      for (const field of builder.fields) {
        if (field.id === 'lang' && field.options?.some(o => o.value === 'ko')) continue;
        const selected = [values[field.id]].flat();
        for (const value of selected) {
          const label = field.options?.find(o => o.value === value)?.label[lang] ?? value;
          assert.ok(text.includes(label), builder.id + '/' + field.id);
        }
      }
    }
  });

  test(`all snippet variables match and preserve multiline input (${lang})`, () => {
    for (const item of promptSnippets) {
      const text = lang === 'ko' ? item.content : item.contentEn;
      assert.ok(text, item.id);
      if (lang === 'en') assert.doesNotMatch(text, /[가-힣]/, item.id);
      const keys = item.variables!.map(v => v.name);
      assert.deepEqual(detectPromptVariables(text), keys, item.id);
      const values = Object.fromEntries(keys.map(k => [k, k + ' $&\nsecond line']));
      const output = substitutePromptVariables(text, values);
      assert.deepEqual(detectPromptVariables(output), [], item.id);
      for (const value of Object.values(values)) assert.ok(output.includes(value), item.id);
    }
  });

  test(`workflow handoffs keep AI output separate from user evidence (${lang})`, () => {
    for (const flow of promptWorkflows) {
      for (const step of flow.steps.slice(1)) {
        const builder = promptBuilders.find(b => b.id === step.builderId)!;
        assert.ok(step.note?.[lang], flow.id);
        const values = prefillBuilder(builder, 'prior answer', lang);
        assert.deepEqual(values, { ...defaultPromptValues(builder.fields, lang), previousResult: 'prior answer' });
        const text = builder.generate(values, lang);
        assert.ok(text.endsWith('prior answer'), flow.id);
        assert.match(text, lang === 'ko' ? /검증 전/ : /unverified reference/, flow.id);
      }
    }
  });
}
