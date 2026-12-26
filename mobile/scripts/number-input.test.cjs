/* global __dirname */
// Run with node --test scripts/number-input.test.cjs from mobile.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const babel = require('@babel/core');

const { code } = babel.transformFileSync(path.join(__dirname, '../src/services/number-input.js'), {
    babelrc: false, configFile: false, plugins: ['@babel/plugin-transform-modules-commonjs'],
});
const numbers = {};
new Function('exports', code)(numbers);

test('commas, Arabic and Persian digits become a plain number', () => {
    for (const typed of ['63.5', '63,5', '\u0666\u0663\u066b\u0665', '\u06f6\u06f3\u066b\u06f5']) {
        assert.equal(numbers.toPlainDigits(typed), '63.5');
    }
    assert.equal(numbers.toPlainDigits(''), '');
    assert.equal(numbers.toPlainDigits(null), '');
    assert.equal(numbers.toPlainDigits('abc'), 'abc');
});
