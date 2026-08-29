function debounce(fn, delay) {
    let timer = null;

    return function (...args) {
        clearTimeout(timer);

        timer = setTimeout(() => {
            fn.apply(this, args);
        }, delay);
    }
}

const search = debounce(keyword => {
    console.log('Searching for:', keyword);
}, 300);


function throttle(fn, limit) {
    let lastTime = 0;

    return function (...args) {
        const now = Date.now();

        if (now - lastTime >= limit) {
            lastTime = now;

            fn.apply(this, args);
        }
    }
}