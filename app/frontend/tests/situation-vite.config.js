import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';
import { fileURLToPath } from 'node:url';

// The actual App.vue, bootstrapped with an isolated test runtime. No production
// app code or live backend is used for test setup.
export default defineConfig({
  define: { 'import.meta.env.VITE_API_BASE_URL': JSON.stringify('http://127.0.0.1:5182') },
  plugins: [{
    name: 'situation-test-bootstrap', enforce: 'pre',
    transform(code, id) {
      if (id.endsWith('/src/components/ThreeCourt.vue')) {
        return code.replace('rendererSubscribers.add(updateRenderer);', 'rendererSubscribers.add(updateRenderer); window.situationTestHotUpdate = updateRenderer;');
      }
      if (id.endsWith('/src/three/courtScene.js')) {
        return code.replace('this.canvas = canvas;', 'this.canvas = canvas; window.situationTestScene = this;');
      }
      if (!id.endsWith('/src/App.vue')) return;
      return code.replace('</script>', `
onMounted(async () => {
  const response = await fetch('/test/situation_state');
  const state = await response.json();
  initialSetup.value = { run_id: 'situation-test', user_team: 'offense' };
  gameState.value = state;
  gameHistory.value = [state];
  aiMode.value = true;
  window.situationTest = {
    state: () => JSON.parse(JSON.stringify(gameState.value)),
    draft: () => JSON.parse(JSON.stringify(situationDraft.value)),
    diagnostics: () => JSON.parse(JSON.stringify(situationDiagnostics.value)),
    updating: () => situationUpdating.value,
    history: () => JSON.parse(JSON.stringify(gameHistory.value)),
    snapshot: () => gameBoardRef.value.getPresentationSnapshot(),
    capture: () => gameBoardRef.value.renderStateToPng({width:640}),
    replay: (states) => {
      replayStates.value = states;
      isManualStepping.value = true;
      applyReplayStateAtIndex(0);
    },
  };
});
</script>`);
    },
  }, vue()],
  resolve: { alias: { '@': fileURLToPath(new URL('../src', import.meta.url)) } },
  server: { proxy: { '/api': 'http://127.0.0.1:8093', '/test': 'http://127.0.0.1:8093' } },
});
