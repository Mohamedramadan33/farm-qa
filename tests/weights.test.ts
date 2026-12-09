import assert from 'node:assert/strict';
import test from 'node:test';
import { isOnnxModelUsable, type ModelStatusInfo } from '../src/services/satellite/treeDetector.ts';

const base: ModelStatusInfo = {
  geminiReady: false,
  onnxReady: false,
  onnxUrl: null,
  backendYoloReady: false,
};

test('the learned tier is off when there are no ONNX weights', () => {
  assert.equal(isOnnxModelUsable(base), false);
});

test('the learned tier is off when the weights are trained on other classes', () => {
  const foreign: ModelStatusInfo = {
    ...base,
    onnxReady: true,
    onnxUrl: '/models/best.onnx',
    onnxClasses: ['person', 'vehicle', 'timber_truck', 'fire', 'smoke', 'elephant'],
    onnxClassesOk: false,
  };
  assert.equal(isOnnxModelUsable(foreign), false);
});

test('the learned tier runs when the weights carry the three tree classes', () => {
  const trees: ModelStatusInfo = {
    ...base,
    onnxReady: true,
    onnxUrl: '/models/best.onnx',
    onnxClasses: ['orchard_tree', 'palm_tree', 'windbreak_tree'],
    onnxClassesOk: true,
  };
  assert.equal(isOnnxModelUsable(trees), true);
});
